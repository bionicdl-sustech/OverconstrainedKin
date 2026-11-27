from __future__ import annotations

import importlib.util
import sys
from math import pi

import numpy as np
import pytest

from ov_kin import (
    AsOvDogOpenBennettFLSolver,
    AsOvDogOpenBennettSolver,
    AsOvDogOpenPlanarFLSolver,
    AsOvDogOpenPlanarSolver,
    AsOvDogOpenSphericalFLSolver,
    AsOvDogOpenSphericalSolver,
    GeneralBennettKinCfg,
    OvRobotKinSolver,
    RobotCfg,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


ALL_FOUR_LEG_SOLVERS = [
    AsOvDogOpenBennettSolver,
    AsOvDogOpenPlanarSolver,
    AsOvDogOpenSphericalSolver,
]

ALL_FL_SOLVERS = [
    AsOvDogOpenBennettFLSolver,
    AsOvDogOpenPlanarFLSolver,
    AsOvDogOpenSphericalFLSolver,
]


def _sample_fl_actuator_pos(rng: np.random.Generator, batch_size: int, num_limbs: int = 1) -> np.ndarray:
    hip = rng.uniform(-pi, pi, size=(batch_size, num_limbs, 1))
    thigh = rng.uniform(0.0, 1.5 * pi, size=(batch_size, num_limbs, 1))
    calf = rng.uniform(-170.0 / 180.0 * pi, -0.05, size=(batch_size, num_limbs, 1))
    return np.concatenate([hip, thigh, calf], axis=-1).astype(np.float64)


def test_numpy_import_isolation():
    """Using backend='numpy' must not require or import torch."""
    solver = AsOvDogOpenBennettSolver(backend="numpy")
    assert solver._backend == "numpy"
    assert solver._device == "cpu"
    assert "torch" not in sys.modules or sys.modules["torch"] is None


def test_backend_validation_and_dtypes():
    with pytest.raises(ValueError, match="Unsupported backend"):
        AsOvDogOpenBennettSolver(backend="jax")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="only supports CPU"):
        AsOvDogOpenBennettSolver(backend="numpy", device="cuda")

    s32 = AsOvDogOpenBennettSolver(backend="numpy", dtype="float64", output_dtype="float32")
    q = np.zeros((2, 4, 3), dtype=np.float32)
    fk32 = s32.fk(q)
    assert isinstance(fk32, np.ndarray)
    assert fk32.dtype == np.float32
    assert fk32.shape == (2, 4, 3)

    s64 = AsOvDogOpenBennettSolver(backend="numpy", dtype=np.float64, output_dtype=np.float64)
    fk64 = s64.fk(q)
    assert fk64.dtype == np.float64


@pytest.mark.parametrize("solver_cls", ALL_FL_SOLVERS)
@pytest.mark.parametrize("batch_size", [1, 256])
def test_numpy_fk_ik_roundtrip_fl(solver_cls, batch_size):
    rng = np.random.default_rng(42)
    solver = solver_cls(backend="numpy", dtype="float64", output_dtype="float64")
    q_gt = _sample_fl_actuator_pos(rng, batch_size=batch_size, num_limbs=1)

    foot_pos = solver.fk(q_gt)
    assert foot_pos.shape == (batch_size, 1, 3)

    # With reference actuator positions (perturbed slightly)
    q_ref = q_gt + rng.normal(0.0, 0.05, size=q_gt.shape)
    q_sol, ik_err, oow = solver.ik(foot_pos, q_ref)

    assert q_sol.shape == (batch_size, 1, 3)
    assert ik_err.shape == (batch_size, 1)
    assert oow.shape == (batch_size, 1)
    assert not np.any(oow)
    assert np.max(ik_err) < 1e-6

    foot_reconstructed = solver.fk(q_sol)
    assert np.allclose(foot_reconstructed, foot_pos, atol=1e-6)

    # Without reference actuator positions
    q_sol_no_ref, ik_err_no_ref, oow_no_ref = solver.ik(foot_pos)
    assert not np.any(oow_no_ref)
    assert np.max(ik_err_no_ref) < 1e-6
    assert np.allclose(solver.fk(q_sol_no_ref), foot_pos, atol=1e-6)


@pytest.mark.parametrize("solver_cls", ALL_FOUR_LEG_SOLVERS)
def test_numpy_four_limb_fk_ik_jacobian_velocity_statics(solver_cls):
    rng = np.random.default_rng(7)
    solver = solver_cls(backend="numpy", dtype="float64", output_dtype="float64")

    # Apply FL/FR/RL/RR sign convention so samples stay inside physical joint quadrant
    q_fl = _sample_fl_actuator_pos(rng, batch_size=8, num_limbs=4)
    signs = np.array([[1, 1, 1], [-1, -1, -1], [-1, -1, -1], [1, 1, 1]], dtype=np.float64)[None, :, :]
    q = q_fl * signs

    foot = solver.fk(q)
    q_sol, ik_err, oow = solver.ik(foot, q)
    assert not np.any(oow)
    assert np.max(ik_err) < 1e-6
    assert np.allclose(solver.fk(q_sol), foot, atol=1e-6)

    # Verify J against central finite differences of fk (accounting for limb sign conventions)
    J = solver.J(q)
    J_inv = solver.J_inverse(q)
    assert J.shape == (8, 4, 3, 3)
    assert J_inv.shape == (8, 4, 3, 3)
    assert np.allclose(J @ J_inv, np.broadcast_to(np.eye(3), (8, 4, 3, 3)), atol=1e-8)

    foot_signs = np.array(solver._robot_cfg.foot_pos_signs_list, dtype=np.float64)[None, :, :, None]
    act_signs = np.array(solver._robot_cfg.actuator_signs_list, dtype=np.float64)[None, :, None, :]
    J_world = foot_signs * J * act_signs

    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(3):
        dq = np.zeros_like(q)
        dq[:, :, j] = eps
        J_fd[:, :, :, j] = (solver.fk(q + dq) - solver.fk(q - dq)) / (2.0 * eps)
    assert np.allclose(J_world, J_fd, atol=1e-6)
    assert np.allclose(J[:, 0], J_fd[:, 0], atol=1e-6)  # FL has all +1 signs

    # Verify velocity kinematics and statics consistency
    q_dot = rng.normal(0.0, 1.0, size=q.shape)
    v_foot = solver.forward_velocity_kinematics(q, q_dot)
    assert np.allclose(v_foot, (J_world @ q_dot[..., None])[..., 0], atol=1e-10)
    q_dot_rec = solver.inverse_velocity_kinematics(q, v_foot)
    assert np.allclose(q_dot_rec, q_dot, atol=1e-8)

    tau = rng.normal(0.0, 5.0, size=q.shape)
    f_foot = solver.forward_statics(q, tau)
    tau_rec = solver.inverse_statics(q, f_foot)
    assert np.allclose(tau_rec, tau, atol=1e-8)

    # Verify knee_pos_from_actuator
    knee_urdf = solver.knee_pos_from_actuator(q, use_urdf_convention=True)
    assert knee_urdf.shape == (8 * 4,)
    assert np.all(knee_urdf >= 0.0)

    knee_signed = solver.knee_pos_from_actuator(q, use_urdf_convention=False)
    assert knee_signed.shape == (8, 4, 1)


def test_numpy_out_of_workspace():
    solver = AsOvDogOpenBennettFLSolver(backend="numpy", dtype="float64", output_dtype="float64")
    far_target = np.array([[[5.0, 5.0, 5.0]]], dtype=np.float64)
    q_sol, ik_err, oow = solver.ik(far_target)
    assert bool(oow[0, 0]) is True
    assert float(ik_err[0, 0]) > 1.0
    assert np.all(np.isfinite(q_sol))


def test_custom_ov_robot_solver_numpy():
    kin_cfg = GeneralBennettKinCfg(
        l=0.162,
        x0=0.377,
        y0=0.018,
        z0=0.07,
        zt=0.0746188,
        beta=60 * pi / 180.0,
        alpha=120 * pi / 180.0,
    )
    robot_cfg = RobotCfg(
        length=0.42,
        width=0.098,
        actuator_signs_list=[[1, 1, 1]],
        foot_pos_signs_list=[[1, 1, 1]],
    )
    solver = OvRobotKinSolver(kin_cfg=kin_cfg, robot_cfg=robot_cfg, backend="numpy", output_dtype="float32")
    q = np.array([[[-0.67, 1.91, -0.74]]], dtype=np.float64)
    fk = solver.fk(q)
    assert fk.dtype == np.float32
    q_sol, err, oow = solver.ik(fk, q)
    assert q_sol.dtype == np.float32
    assert not bool(oow[0, 0])
    assert float(err[0, 0]) < 1e-4


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
@pytest.mark.parametrize("solver_cls", ALL_FOUR_LEG_SOLVERS)
def test_torch_numpy_parity(solver_cls):
    import torch

    rng = np.random.default_rng(123)
    np_solver = solver_cls(backend="numpy", dtype="float64", output_dtype="float64")
    th_solver = solver_cls(backend="torch", device="cpu", dtype=torch.float64, output_dtype=torch.float64)

    q_fl = _sample_fl_actuator_pos(rng, batch_size=32, num_limbs=4)
    signs = np.array([[1, 1, 1], [-1, -1, -1], [-1, -1, -1], [1, 1, 1]], dtype=np.float64)[None, :, :]
    q_np = q_fl * signs
    q_th = torch.tensor(q_np, dtype=torch.float64)

    assert np.allclose(np_solver.fk(q_np), th_solver.fk(q_th).numpy(), atol=1e-12)
    assert np.allclose(np_solver.J(q_np), th_solver.J(q_th).numpy(), atol=1e-12)
    assert np.allclose(np_solver.J_inverse(q_np), th_solver.J_inverse(q_th).numpy(), atol=1e-10)

    foot_np = np_solver.fk(q_np)
    foot_th = th_solver.fk(q_th)
    q_sol_np, err_np, oow_np = np_solver.ik(foot_np, q_np)
    q_sol_th, err_th, oow_th = th_solver.ik(foot_th, q_th)
    assert np.allclose(q_sol_np, q_sol_th.numpy(), atol=1e-10)
    assert np.allclose(err_np, err_th.numpy(), atol=1e-12)
    assert np.array_equal(oow_np, oow_th.numpy())
