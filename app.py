import os
import gc
import time
import math
import numpy as np
import yourdfpy
import viser
from viser.extras import ViserUrdf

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

_urdf_cache: dict[str, yourdfpy.URDF] = {}
_solver_cache: dict = {}
_current_morph: str | None = None

def _strip_urdf_meshes(urdf: yourdfpy.URDF) -> None:
    """彻底释放 mesh 几何，但保留 joint/link 拓扑（update_cfg 需要它）。"""
    # 1) 清 trimesh.Scene
    for attr in ("scene", "collision_scene", "scene_collision"):
        scene = getattr(urdf, attr, None)
        if scene is not None and hasattr(scene, "geometry"):
            try:
                scene.geometry.clear()
            except Exception:
                pass

    # 2) 清 robot 里的 visuals / collisions（这是 135 MB 的真正来源）
    robot = getattr(urdf, "robot", None)
    if robot is not None:
        for link in getattr(robot, "links", []) or []:
            for v in getattr(link, "visuals", []) or []:
                g = getattr(v, "geometry", None)
                if g is not None:
                    if hasattr(g, "meshes"):
                        g.meshes = []
                    if hasattr(g, "mesh"):
                        g.mesh = None
            for c in getattr(link, "collisions", []) or []:
                g = getattr(c, "geometry", None)
                if g is not None:
                    if hasattr(g, "meshes"):
                        g.meshes = []
                    if hasattr(g, "mesh"):
                        g.mesh = None

def _evict_other_morphs(keep: str) -> None:
    """Drop every morph except `keep` from the caches, then GC."""
    global _current_morph
    if _current_morph == keep:
        return
    for name in list(_urdf_cache.keys()):
        if name != keep:
            _strip_urdf_meshes(_urdf_cache.pop(name))
    for name in list(_solver_cache.keys()):
        if name != keep:
            _solver_cache.pop(name)
    _current_morph = keep
    gc.collect()
    _log_mem(f"after eviction (keep={keep})")

def _load_urdf(morph: str) -> yourdfpy.URDF:
    # 关掉我们不需要的东西，减少内存
    return yourdfpy.URDF.load(
        URDF_PATHS[morph],
        mesh_dir=ASSET_DIR,
        build_scene_graph=True,
        build_collision_scene_graph=False,
        load_collision_meshes=False,
    )

def get_urdf(morph: str) -> yourdfpy.URDF:
    """URDF **with meshes**, needed to construct a ViserUrdf."""
    _evict_other_morphs(morph)
    cached = _urdf_cache.get(morph)
    if cached is not None:
        scene = getattr(cached, "scene", None)
        if scene is not None and len(getattr(scene, "geometry", {})) > 0:
            return cached
    _log_mem(f"loading URDF meshes for {morph}")
    urdf = _load_urdf(morph)
    _urdf_cache[morph] = urdf
    _log_mem(f"loaded URDF meshes for {morph}")
    return urdf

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
server = viser.ViserServer(host="0.0.0.0", port=7860, label="AsOverDog Kinematics")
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

    # ⬅️ 改动：加 release_after 参数，创建 ViserUrdf 后可选择立即剥离 mesh
    def load_urdf_for_client(morph_name: str):
        # 1) 先移除旧 ViserUrdf
        if state["viser_urdf"] is not None:
            try:
                state["viser_urdf"].remove()
            except Exception:
                pass
            state["viser_urdf"] = None
            gc.collect()
            _log_mem("after removing old ViserUrdf")

        # 2) 从磁盘新鲜加载 URDF（不走缓存，避免遗留引用）
        _log_mem(f"loading URDF meshes for {morph_name}")
        urdf = yourdfpy.URDF.load(
            URDF_PATHS[morph_name],
            mesh_dir=ASSET_DIR,
            build_collision_scene_graph=False,
            load_collision_meshes=False,
        )
        _log_mem(f"loaded URDF meshes for {morph_name}")

        # 3) 创建 ViserUrdf（此刻 mesh 已推送给浏览器）
        state["viser_urdf"] = ViserUrdf(
            client, urdf_or_path=urdf, root_node_name="/robot"
        )
        _log_mem(f"after building ViserUrdf for {morph_name}")

        # 4) 立即剥离 URDF 的 mesh —— ViserUrdf._urdf 仍引用它，但 update_cfg 只需要拓扑
        _strip_urdf_meshes(urdf)
        gc.collect()
        _log_mem(f"after stripping meshes for {morph_name}")

    # 默认不剥离，切换回来时无需重载。内存仍不够就改成 True。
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
    gc.collect()
    _log_mem("client disconnected")

if __name__ == "__main__":
    _log_mem("startup complete")
    print("Viser server running at http://localhost:7860")
    while True:
        time.sleep(1.0)