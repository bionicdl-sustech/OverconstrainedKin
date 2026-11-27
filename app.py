import os
import gc
import time
import math
import ctypes
import xml.etree.ElementTree as ET
import numpy as np
import viser

from ov_kin.as_over_dog_open_kinematics import (
    AsOvDogOpenBennettSolver,
    AsOvDogOpenPlanarSolver,
    AsOvDogOpenSphericalSolver,
)

# ---------------------------------------------------------------------------
# 1. User-Configurable Default Standing Actuator Positions (Shape: 4 x 3)
# ---------------------------------------------------------------------------
DEFAULT_STANDING_ACT_POS = {
    "Bennett": [
        [-0.67,  1.91, -0.74],
        [ 0.67, -1.91,  0.74],
        [ 0.67, -1.91,  0.74],
        [-0.67,  1.91, -0.74],
    ],
    "Planar": [
        [-1.38,  2.39, -1.52],
        [ 1.38, -2.39,  1.52],
        [ 1.38, -2.39,  1.52],
        [-1.38,  2.39, -1.52],
    ],
    "Spherical": [
        [-0.94,  2.43, -1.57],
        [ 0.94, -2.43,  1.57],
        [ 0.94, -2.43,  1.57],
        [-0.94,  2.43, -1.57],
    ],
}

LEGS = ["FL", "FR", "RL", "RR"]
ACTUATOR_LIMITS = {
    "FL": {"hip": (-math.pi, 0.5236), "thigh": (0.0, 4.71), "calf": (-2.617994, 0.0)},
    "FR": {"hip": (-0.5236, math.pi), "thigh": (-4.71, 0.0), "calf": (0.0, 2.617994)},
    "RL": {"hip": (-0.5236, math.pi), "thigh": (-4.71, 0.0), "calf": (0.0, 2.617994)},
    "RR": {"hip": (-math.pi, 0.5236), "thigh": (0.0, 4.71), "calf": (-2.617994, 0.0)},
}

ACT_LOWER_BOUNDS = np.array(
    [[
        [ACTUATOR_LIMITS[leg]["hip"][0], ACTUATOR_LIMITS[leg]["thigh"][0], ACTUATOR_LIMITS[leg]["calf"][0]]
        for leg in LEGS
    ]],
    dtype=np.float64,
)
ACT_UPPER_BOUNDS = np.array(
    [[
        [ACTUATOR_LIMITS[leg]["hip"][1], ACTUATOR_LIMITS[leg]["thigh"][1], ACTUATOR_LIMITS[leg]["calf"][1]]
        for leg in LEGS
    ]],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# 2. Lazy loading: keep ONLY ONE morphology's URDF + solver in memory
# ---------------------------------------------------------------------------
ASSET_DIR = os.path.join(os.path.dirname(__file__), "assets")

URDF_PATHS = {
    "Bennett":   os.path.join(ASSET_DIR, "AsOverDogOpenBennett.urdf"),
    "Planar":    os.path.join(ASSET_DIR, "AsOverDogOpenPlanar.urdf"),
    "Spherical": os.path.join(ASSET_DIR, "AsOverDogOpenSpherical.urdf"),
}

SOLVER_CLASSES = {  # ⬅️ 改动：只存类，不存实例
    "Bennett":   AsOvDogOpenBennettSolver,
    "Planar":    AsOvDogOpenPlanarSolver,
    "Spherical": AsOvDogOpenSphericalSolver,
}

def _mem_mb() -> float:
    """Read RSS from /proc (Linux only); -1 if unavailable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0

def _log_mem(tag: str) -> None:
    print(f"[mem] {tag}: {_mem_mb():.1f} MB", flush=True)

def _trim_memory() -> None:
    """Return freed heap pages to the OS on Linux/glibc."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


_solver_cache: dict = {}
_current_morph: str | None = None


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert URDF extrinsic XYZ (intrinsic ZYX) RPY angles to (w, x, y, z) quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y, z)


def _quat_mul_wxyz(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _axis_angle_to_quat_wxyz(
    axis: tuple[float, float, float], angle: float
) -> tuple[float, float, float, float]:
    half = angle * 0.5
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def _parse_origin(elem: ET.Element | None) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if elem is None:
        return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    xyz = tuple(float(v) for v in elem.attrib.get("xyz", "0 0 0").split())
    rpy = tuple(float(v) for v in elem.attrib.get("rpy", "0 0 0").split())
    return xyz, _rpy_to_quat_wxyz(*rpy)


class LiteViserUrdf:
    """Lightweight URDF visualizer that streams raw .glb bytes via add_glb without trimesh/yourdfpy."""

    def __init__(
        self,
        client: viser.ClientHandle,
        urdf_path: str,
        asset_dir: str,
        root_node_name: str = "/robot",
    ) -> None:
        self._root_frame = client.scene.add_frame(root_node_name, show_axes=False)
        self._joint_frames: dict[str, tuple[viser.FrameHandle, tuple[float, float, float, float], tuple[float, float, float]]] = {}

        root = ET.parse(urdf_path).getroot()
        links_visuals: dict[str, list[tuple[str, tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]]]] = {}
        for link_el in root.findall("link"):
            lname = link_el.attrib["name"]
            visuals = []
            for vis_el in link_el.findall("visual"):
                mesh_el = vis_el.find("geometry/mesh")
                if mesh_el is None:
                    continue
                xyz, wxyz = _parse_origin(vis_el.find("origin"))
                scale_vals = tuple(float(v) for v in mesh_el.attrib.get("scale", "1 1 1").split())
                scale = scale_vals if len(scale_vals) == 3 else (scale_vals[0], scale_vals[0], scale_vals[0])
                visuals.append((mesh_el.attrib["filename"], xyz, wxyz, scale))
            links_visuals[lname] = visuals

        children_by_parent: dict[str, list[tuple[str, str, str, tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]]]] = {}
        child_links: set[str] = set()
        for joint_el in root.findall("joint"):
            jname = joint_el.attrib["name"]
            jtype = joint_el.attrib.get("type", "fixed")
            parent_name = joint_el.find("parent").attrib["link"]
            child_name = joint_el.find("child").attrib["link"]
            xyz, wxyz = _parse_origin(joint_el.find("origin"))
            axis_el = joint_el.find("axis")
            axis_raw = tuple(float(v) for v in axis_el.attrib.get("xyz", "1 0 0").split()) if axis_el is not None else (1.0, 0.0, 0.0)
            norm = math.sqrt(axis_raw[0] ** 2 + axis_raw[1] ** 2 + axis_raw[2] ** 2) or 1.0
            axis = (axis_raw[0] / norm, axis_raw[1] / norm, axis_raw[2] / norm)
            children_by_parent.setdefault(parent_name, []).append(
                (jname, jtype, child_name, xyz, wxyz, axis)
            )
            child_links.add(child_name)

        root_links = [lname for lname in links_visuals if lname not in child_links]
        glb_cache: dict[str, bytes] = {}

        def _attach_link(link_name: str, parent_path: str) -> None:
            link_path = f"{parent_path}/{link_name}"
            for idx, (rel_mesh, v_xyz, v_wxyz, scale) in enumerate(links_visuals.get(link_name, [])):
                mesh_path = os.path.join(asset_dir, rel_mesh)
                if mesh_path not in glb_cache:
                    with open(mesh_path, "rb") as f:
                        glb_cache[mesh_path] = f.read()
                client.scene.add_glb(
                    name=f"{link_path}/visual_{idx}",
                    glb_data=glb_cache[mesh_path],
                    scale=scale,
                    wxyz=v_wxyz,
                    position=v_xyz,
                )

            for jname, jtype, child_name, j_xyz, j_wxyz, axis in children_by_parent.get(link_name, []):
                child_path = f"{link_path}/{child_name}"
                frame = client.scene.add_frame(
                    child_path,
                    show_axes=False,
                    wxyz=j_wxyz,
                    position=j_xyz,
                )
                if jtype in ("revolute", "continuous"):
                    self._joint_frames[jname] = (frame, j_wxyz, axis)
                _attach_link(child_name, link_path)

        for root_link in root_links:
            client.scene.add_frame(f"{root_node_name}/{root_link}", show_axes=False)
            _attach_link(root_link, root_node_name)

        glb_cache.clear()

    def update_cfg(self, cfg: dict[str, float]) -> None:
        for jname, angle in cfg.items():
            entry = self._joint_frames.get(jname)
            if entry is None:
                continue
            frame, q_origin, axis = entry
            frame.wxyz = _quat_mul_wxyz(q_origin, _axis_angle_to_quat_wxyz(axis, angle))

    def remove(self) -> None:
        if self._root_frame is not None:
            try:
                self._root_frame.remove()
            except Exception:
                pass
            self._root_frame = None
        self._joint_frames.clear()


def _evict_other_morphs(keep: str) -> None:
    """Drop every morph except `keep` from the solver cache, then GC."""
    global _current_morph
    if _current_morph == keep:
        return
    for name in list(_solver_cache.keys()):
        if name != keep:
            _solver_cache.pop(name)
    _current_morph = keep
    _trim_memory()
    _log_mem(f"after eviction (keep={keep})")


def get_solver(morph: str):
    _evict_other_morphs(morph)
    if morph not in _solver_cache:
        _solver_cache[morph] = SOLVER_CLASSES[morph](
            backend="numpy", dtype="float64", output_dtype="float64"
        )
    return _solver_cache[morph]


def get_default_act_array(morph_name: str) -> np.ndarray:
    return np.array([DEFAULT_STANDING_ACT_POS[morph_name]], dtype=np.float64)


def compute_urdf_joint_dict(solver, act_pos: np.ndarray) -> dict[str, float]:
    act_np = act_pos[0]
    knee_np = solver.knee_pos_from_actuator(act_pos, use_urdf_convention=True).reshape(-1)
    joint_cfg = {}
    for i, leg in enumerate(LEGS):
        knee_angle = float(knee_np[i])
        joint_cfg[f"motor_hip_{leg}"]   = float(act_np[i, 0])
        joint_cfg[f"motor_thigh_{leg}"] = float(act_np[i, 1])
        joint_cfg[f"motor_calf_{leg}"]  = float(act_np[i, 2])
        joint_cfg[f"knee_real_{leg}"]   = knee_angle
        joint_cfg[f"knee_oppo_{leg}"]   = knee_angle
    return joint_cfg


# ---------------------------------------------------------------------------
# 3. Viser server & per-client session
# ---------------------------------------------------------------------------
port = int(os.environ.get("PORT", 7860))
server = viser.ViserServer(host="0.0.0.0", port=port, label="AsOverDog Kinematics")
_log_mem("after ViserServer init")
_active_clients: set[int] = set()

@server.on_client_connect
def handle_new_client(client: viser.ClientHandle) -> None:
    _log_mem("client connected")

    _active_clients.add(client.client_id)
    if len(_active_clients) > 1:
        # 提示用户：不要再开标签页
        client.gui.add_markdown(
            "⚠️ This demo only works with one client. Please close it in other tabs and refresh."
        )
        # 可选：拒绝当前客户端，避免继续创建场景
        # client.close()  # 取决于 viser 版本 API
        return
    
    client.camera.position = (0.75, -0.75, 0.45)
    client.camera.look_at = (0.0, 0.0, -0.05)
    client.scene.add_grid("/ground", width=2.0, height=2.0, position=(0.0, 0.0, -0.32))

    state = {
        "morph": "Bennett",
        "updating": False,
        "act_pos": get_default_act_array("Bennett"),
        "viser_urdf": None,
    }

    def load_urdf_for_client(morph_name: str):
        if state["viser_urdf"] is not None:
            state["viser_urdf"].remove()
            state["viser_urdf"] = None
            _trim_memory()
            _log_mem("after removing old LiteViserUrdf")

        _log_mem(f"loading LiteViserUrdf for {morph_name}")
        state["viser_urdf"] = LiteViserUrdf(
            client,
            urdf_path=URDF_PATHS[morph_name],
            asset_dir=ASSET_DIR,
            root_node_name="/robot",
        )
        _trim_memory()
        _log_mem(f"after loading LiteViserUrdf for {morph_name}")

    load_urdf_for_client(state["morph"])

    # --- Top GUI ---
    with client.gui.add_folder("Robot Morphology & Status"):
        morph_dropdown = client.gui.add_dropdown(
            "Morphology",
            options=["Bennett", "Planar", "Spherical"],
            initial_value="Bennett",
        )
        status_md = client.gui.add_markdown("**Status:** All 4 limbs in workspace ✅")
        reset_btn = client.gui.add_button("Reset to Standing Pose")

    act_sliders = {}
    foot_sliders = {}
    foot_gizmos = {}

    solver = get_solver(state["morph"])            # ⬅️ 改动
    init_fk = solver.fk(state["act_pos"])[0]

    # --- Per-leg folders & gizmos ---
    for i, leg in enumerate(LEGS):
        hip_lim   = ACTUATOR_LIMITS[leg]["hip"]
        thigh_lim = ACTUATOR_LIMITS[leg]["thigh"]
        calf_lim  = ACTUATOR_LIMITS[leg]["calf"]

        with client.gui.add_folder(f"Limb {leg}", expand_by_default=(i == 0)):
            q1_s = client.gui.add_slider(f"{leg} Hip (q1) [rad]",   min=hip_lim[0],   max=hip_lim[1],   step=0.005, initial_value=float(state["act_pos"][0, i, 0]))
            q2_s = client.gui.add_slider(f"{leg} Thigh (q2) [rad]", min=thigh_lim[0], max=thigh_lim[1], step=0.005, initial_value=float(state["act_pos"][0, i, 1]))
            q3_s = client.gui.add_slider(f"{leg} Calf (q3) [rad]",  min=calf_lim[0],  max=calf_lim[1],  step=0.005, initial_value=float(state["act_pos"][0, i, 2]))
            act_sliders[leg] = (q1_s, q2_s, q3_s)

            fx_s = client.gui.add_slider(f"{leg} Foot X [m]", min=-0.65, max=0.65, step=0.001, initial_value=float(init_fk[i, 0]))
            fy_s = client.gui.add_slider(f"{leg} Foot Y [m]", min=-0.40, max=0.40, step=0.001, initial_value=float(init_fk[i, 1]))
            fz_s = client.gui.add_slider(f"{leg} Foot Z [m]", min=-0.45, max=0.25, step=0.001, initial_value=float(init_fk[i, 2]))
            foot_sliders[leg] = (fx_s, fy_s, fz_s)

        gizmo = client.scene.add_transform_controls(
            f"/foot_target_{leg}",
            position=tuple(init_fk[i]),
            scale=0.075,
            disable_rotations=True,
        )
        foot_gizmos[leg] = gizmo

        def make_fk_callback(leg_idx=i, leg_name=leg):
            def _on_act_change(_event):
                if state["updating"]:
                    return
                state["updating"] = True
                try:
                    q1_s, q2_s, q3_s = act_sliders[leg_name]
                    state["act_pos"][0, leg_idx, 0] = q1_s.value
                    state["act_pos"][0, leg_idx, 1] = q2_s.value
                    state["act_pos"][0, leg_idx, 2] = q3_s.value
                    sync_from_actuators(status_text=f"**Mode:** Forward Kinematics ({leg_name})")
                finally:
                    state["updating"] = False
            return _on_act_change

        for s in act_sliders[leg]:
            s.on_update(make_fk_callback())

        def make_ik_slider_callback(leg_idx=i, leg_name=leg):
            def _on_foot_slider(_event):
                if state["updating"]:
                    return
                state["updating"] = True
                try:
                    fx_s, fy_s, fz_s = foot_sliders[leg_name]
                    target_pos = np.array([fx_s.value, fy_s.value, fz_s.value], dtype=np.float64)
                    run_ik_for_leg(leg_idx, target_pos, update_gizmo=True)
                finally:
                    state["updating"] = False
            return _on_foot_slider

        for s in foot_sliders[leg]:
            s.on_update(make_ik_slider_callback())

        def make_gizmo_callback(leg_idx=i, leg_name=leg):
            def _on_gizmo_drag(_event):
                if state["updating"]:
                    return
                state["updating"] = True
                try:
                    g_pos = np.array(foot_gizmos[leg_name].position, dtype=np.float64)
                    run_ik_for_leg(leg_idx, g_pos, update_gizmo=False)
                finally:
                    state["updating"] = False
            return _on_gizmo_drag

        gizmo.on_update(make_gizmo_callback())

    # --- Sync helpers ---
    def sync_from_actuators(status_text: str | None = None, update_gizmo: bool = True):
        cur_solver = get_solver(state["morph"])      # ⬅️ 改动
        joint_cfg = compute_urdf_joint_dict(cur_solver, state["act_pos"])
        state["viser_urdf"].update_cfg(joint_cfg)

        fk_all = cur_solver.fk(state["act_pos"])[0]
        for idx, leg in enumerate(LEGS):
            q1_s, q2_s, q3_s = act_sliders[leg]
            q1_s.value = float(state["act_pos"][0, idx, 0])
            q2_s.value = float(state["act_pos"][0, idx, 1])
            q3_s.value = float(state["act_pos"][0, idx, 2])

            fx_s, fy_s, fz_s = foot_sliders[leg]
            fx_s.value = float(fk_all[idx, 0])
            fy_s.value = float(fk_all[idx, 1])
            fz_s.value = float(fk_all[idx, 2])

            if update_gizmo:
                foot_gizmos[leg].position = tuple(fk_all[idx])

        if status_text is not None:
            status_md.content = status_text

    def run_ik_for_leg(leg_idx: int, target_xyz: np.ndarray, update_gizmo: bool = True):
        cur_solver = get_solver(state["morph"])      # ⬅️ 改动
        all_feet = cur_solver.fk(state["act_pos"]).copy()
        all_feet[0, leg_idx] = target_xyz

        act_sol, ik_errors, oow = cur_solver.ik(all_feet, state["act_pos"])

        raw_leg_act = act_sol[0, leg_idx]
        min_b = ACT_LOWER_BOUNDS[0, leg_idx]
        max_b = ACT_UPPER_BOUNDS[0, leg_idx]
        limit_violated = bool(np.any((raw_leg_act < min_b - 1e-4) | (raw_leg_act > max_b + 1e-4)))

        state["act_pos"] = np.clip(act_sol, ACT_LOWER_BOUNDS, ACT_UPPER_BOUNDS)

        actual_fk = cur_solver.fk(state["act_pos"])[0, leg_idx]
        actual_err_mm = float(np.linalg.norm(actual_fk - target_xyz)) * 1000.0
        is_oow = bool(oow[0, leg_idx])
        leg_name = LEGS[leg_idx]

        if is_oow:
            msg = f"**Status:** ⚠️ `{leg_name}` Out of Workspace! (Residual Error: `{actual_err_mm:.2f} mm`)"
        elif limit_violated:
            msg = f"**Status:** ⚠️ `{leg_name}` Hit Actuator Joint Limit! (Clamped Error: `{actual_err_mm:.2f} mm`)"
        else:
            msg = f"**Status:** ✅ `{leg_name}` IK Solved (FK Error: `{actual_err_mm:.4f} mm`)"

        sync_from_actuators(status_text=msg, update_gizmo=update_gizmo)

    @morph_dropdown.on_update
    def _(_event):
        if state["updating"]:
            return
        state["updating"] = True
        try:
            state["morph"] = morph_dropdown.value
            state["act_pos"] = get_default_act_array(state["morph"])
            # ⬅️ 关键：切换时强制驱逐旧形态的 URDF + solver，再加载新的
            load_urdf_for_client(state["morph"])
            sync_from_actuators(status_text=f"**Switched to:** `{state['morph']}`")
            _log_mem(f"after switch to {state['morph']}")
        finally:
            state["updating"] = False

    @reset_btn.on_click
    def _(_event):
        state["updating"] = True
        try:
            state["act_pos"] = get_default_act_array(state["morph"])
            sync_from_actuators(status_text="**Status:** Reset to standing pose ✅")
        finally:
            state["updating"] = False

    state["updating"] = True
    sync_from_actuators()
    state["updating"] = False

@server.on_client_disconnect
def handle_disconnect(client: viser.ClientHandle) -> None:
    _active_clients.discard(client.client_id)
    _trim_memory()
    _log_mem("client disconnected")

if __name__ == "__main__":
    _log_mem("startup complete")
    print(f"Viser server running at http://localhost:{port}")
    while True:
        time.sleep(1.0)