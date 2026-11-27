from __future__ import annotations

from math import cos, pi, sin, sqrt
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from ov_kin.backends import Backend, BackendName, get_backend, infer_backend

if TYPE_CHECKING:
    import torch

ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _skew_symmetric(v: ArrayLike, xp: Backend | None = None) -> ArrayLike:
    """
    Calculate the skew symmetric matrix of a vector.

    Args:
        v (ArrayLike): vector in shape of (n, 3)
        xp (Backend | None): optional backend instance
    """
    if xp is None:
        xp = infer_backend(v)
    batch_size = v.shape[0]
    zeros = xp.zeros_like(v[:, 0])
    matrix = xp.stack(
        (zeros, -v[:, 2], v[:, 1], v[:, 2], zeros, -v[:, 0], -v[:, 1], v[:, 0], zeros),
        axis=1,
    )
    return matrix.reshape(batch_size, 3, 3)


def exp_rotation(w: ArrayLike, theta: ArrayLike, xp: Backend | None = None) -> ArrayLike:
    if xp is None:
        xp = infer_backend(w)
    w_hat = _skew_symmetric(w, xp=xp)
    w_hat_square = w_hat @ w_hat

    eye_3 = xp.eye(3, dtype=w.dtype)[None, :, :]
    sin_theta = xp.sin(theta)[:, None, None]
    one_minus_cos = (1.0 - xp.cos(theta))[:, None, None]

    return eye_3 + sin_theta * w_hat + one_minus_cos * w_hat_square


def exp_motion(s: ArrayLike, theta: ArrayLike, xp: Backend | None = None) -> ArrayLike:
    """
    Calculate the motion matrix given the screw axis and angle.

    Args:
        s (ArrayLike): screw axis in shape of (n, 6)
        theta (ArrayLike): angle in shape of (n,)
        xp (Backend | None): optional backend instance
    """
    if xp is None:
        xp = infer_backend(s)
    w = s[:, :3]
    v = s[:, 3:]
    w = w / xp.norm(w, axis=-1, keepdims=True)
    R = exp_rotation(w, theta, xp=xp)
    w_skew = _skew_symmetric(w, xp=xp)
    w_skew_square = w_skew @ w_skew

    theta_mat = theta.reshape(-1, 1, 1)
    I_theta = xp.eye(3, dtype=s.dtype)[None, :, :] * theta_mat
    one_minus_cos_theta = 1.0 - xp.cos(theta_mat)
    theta_minus_sin_theta = theta_mat - xp.sin(theta_mat)

    t = (I_theta + one_minus_cos_theta * w_skew + theta_minus_sin_theta * w_skew_square) @ v.reshape(-1, 3, 1)

    bottom_row = xp.zeros((theta.shape[0], 1, 4), dtype=s.dtype)
    bottom_row[:, 0, 3] = 1.0

    transform = xp.cat((xp.cat((R, t), axis=-1), bottom_row), axis=-2)
    return transform


def adjoint_transform(T: ArrayLike, xp: Backend | None = None) -> ArrayLike:
    """
    Calculate the adjoint transformation matrix given the transformation matrix.

    Args:
        T (ArrayLike): transformation matrix in shape of (n, 4, 4)
        xp (Backend | None): optional backend instance
    """
    if xp is None:
        xp = infer_backend(T)
    R = T[:, :3, :3]
    p = T[:, :3, 3]
    p_skew = _skew_symmetric(p, xp=xp)
    p_cross_R = p_skew @ R
    adj_T = xp.zeros((T.shape[0], 6, 6), dtype=T.dtype)
    adj_T[:, 0:3, 0:3] = R
    adj_T[:, 3:6, 0:3] = p_cross_R
    adj_T[:, 3:6, 3:6] = R
    return adj_T


class GeneralBennettKinSolver:
    def __init__(
        self,
        l,
        x0,
        y0,
        z0,
        zt,
        beta,
        alpha,
        thigh_offset=0.0,
        knee_offset=0.0,
        device: Any = None,
        dtype: Any = "float64",
        output_dtype: Any = "float32",
        backend: BackendName = "torch",
    ):
        self._xp = get_backend(backend=backend, device=device, dtype=dtype, output_dtype=output_dtype)
        self.backend = self._xp.name
        self.device = self._xp.device
        self.dtype = self._xp.dtype
        self.output_dtype = self._xp.output_dtype

        self.thigh_offset = thigh_offset  # Motor thigh angular offset in radians
        self.knee_offset = knee_offset  # Motor knee angular offset in radians

        self.l = l  # Linkage length, same length for all links
        self.x0 = x0  # x pos of foot in initial configuration
        self.y0 = y0  # y pos of foot in initial configuration
        self.z0 = z0  # z pos of foot in initial configuration
        self.zt = zt  # z position of the knee joint origin
        self.beta = beta  # Bennett linkage beta in radians
        self.alpha = alpha  # Bennett linkage alpha in radians

        self.sin_beta = sin(self.beta)
        self.cos_beta = cos(self.beta)

        self.A = -self.y0 * cos(self.beta) - self.z0 * sin(self.beta) + self.zt * sin(self.beta)
        self.B = -self.y0 * sin(self.beta) + self.z0 * cos(self.beta) - self.zt * cos(self.beta)
        self.C = self.x0 - self.l
        self.D = self.y0 * sin(self.beta) * cos(self.beta) - self.z0 * cos(self.beta) ** 2 - self.zt * sin(self.beta) ** 2

        self.E = -self.zt * sin(self.beta)
        self.K = self.A**2 + self.B**2 * sin(self.beta) ** 2 + self.C**2 + self.D**2 + self.l**2
        self.M = 2 * (self.C * self.l + self.A * self.E)
        self.N = 2 * (self.A * self.l - self.C * self.E)
        self.H = sqrt(self.M**2 + self.N**2)

        # Get the transformation matrix for the initial configuration
        self._M0 = self._xp.eye(4)
        self._M0[0, 3] = self.x0
        self._M0[1, 3] = self.y0
        self._M0[2, 3] = self.z0

        # Get screw axis
        self.hip_axis = self._xp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.thigh_axis = self._xp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.knee_axis = self._xp.array([0.0, -self.sin_beta, self.cos_beta, 0.0, 0.0, 1.0])
        point_on_knee_axis = self._xp.array([self.l, 0.0, self.zt])
        self.knee_axis[3:6] = self._xp.cross(-self.knee_axis[:3], point_on_knee_axis)

        # Calculate body screw axis
        self._M0_inv = self._xp.inv(self._M0)
        adj_M0_inv = adjoint_transform(self._M0_inv[None, :, :], xp=self._xp)[0]
        self.hip_axis_b = adj_M0_inv @ self.hip_axis
        self.thigh_axis_b = adj_M0_inv @ self.thigh_axis
        self.knee_axis_b = adj_M0_inv @ self.knee_axis

        # Calculate Bennett K
        self.bennett_K = sin(0.5 * (beta + alpha)) / sin(0.5 * (beta - alpha))

    """Open Chain - Actuator Model Mapping Functions"""

    def actuator_pos_from_open_chain(self, open_chain_joint_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        actuator_pos = xp.copy(xp.asarray(open_chain_joint_pos))
        # Convert open chain joint positions to cad open chain positions
        actuator_pos[:, 1] += self.thigh_offset
        actuator_pos[:, 2] += self.knee_offset
        # Convert cad open chain positions to actuator positions
        actuator_pos[:, 2] = 2 * xp.atan(-xp.tan(actuator_pos[:, 2] / 2) / self.bennett_K)
        return actuator_pos

    def open_chain_pos_from_actuator(self, actuator_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        open_chain_pos = xp.copy(xp.asarray(actuator_pos))
        # Convert actuator positions to cad open chain positions
        open_chain_pos[:, 2] = 2 * xp.atan(-self.bennett_K * xp.tan(open_chain_pos[:, 2] / 2))
        # Convert cad open chain positions to open chain joint positions
        open_chain_pos[:, 1] -= self.thigh_offset
        open_chain_pos[:, 2] -= self.knee_offset
        return open_chain_pos

    def knee_pos_from_actuator(self, actuator_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        actuator_arr = xp.asarray(actuator_pos)
        return 2 * xp.atan(-self.bennett_K * xp.tan(actuator_arr[:, 2] / 2))

    def velocity_mapping(self, actuator_joint_pos: ArrayLike) -> ArrayLike:
        """Calculate the velocity mapping from actuator joint velocities to open chain joint velocities.

        Args:
            actuator_joint_pos (ArrayLike): Actuator joint positions of shape (N, 3).
        Returns:
            ArrayLike: Velocity mapping matrix of shape (N, 3, 3).
        """
        xp = self._xp
        actuator_arr = xp.asarray(actuator_joint_pos)
        velocity_mapping = xp.zeros((actuator_arr.shape[0], 3, 3))
        velocity_mapping[:, 0, 0] = 1.0
        velocity_mapping[:, 1, 1] = 1.0
        motor_calf_joint_pos = actuator_arr[:, 2]
        velocity_mapping[:, 2, 2] = -self.bennett_K / (
            xp.cos(motor_calf_joint_pos / 2) ** 2 + self.bennett_K**2 * xp.sin(motor_calf_joint_pos / 2) ** 2
        )
        return velocity_mapping

    """Forward Kinematics Functions"""

    def forward_kinematics(self, actuator_joint_pos: ArrayLike) -> ArrayLike:
        open_chain_joint_pos = self.open_chain_pos_from_actuator(actuator_joint_pos)
        return self.forward_kinematics_open_chain(open_chain_joint_pos)

    def forward_kinematics_open_chain(self, open_chain_joint_pos: ArrayLike) -> ArrayLike:
        """Forward kinematics for the open chain joint positions.

        Args:
            open_chain_joint_pos (ArrayLike): Open chain joint positions of shape (N, 3).
        Returns:
            ArrayLike: Forward kinematics positions of shape (N, 3).
        """
        return self.forward_kinematics_open_chain_full(open_chain_joint_pos)[:, :3, 3]

    def forward_kinematics_open_chain_full(self, open_chain_joint_pos: ArrayLike) -> ArrayLike:
        """Forward kinematics for the open chain joint positions.

        Args:
            open_chain_joint_pos (ArrayLike): Open chain joint positions of shape (N, 3).
        Returns:
            ArrayLike: Forward kinematics transformation matrices of shape (N, 4, 4).
        """
        xp = self._xp
        joint_arr = xp.asarray(open_chain_joint_pos)
        batch_dim = joint_arr.shape[0]
        hip_axis = xp.broadcast_to(self.hip_axis[None, :], (batch_dim, 6))
        thigh_axis = xp.broadcast_to(self.thigh_axis[None, :], (batch_dim, 6))
        knee_axis = xp.broadcast_to(self.knee_axis[None, :], (batch_dim, 6))

        T = exp_motion(hip_axis, joint_arr[:, 0], xp=xp)
        T = T @ exp_motion(thigh_axis, joint_arr[:, 1], xp=xp)
        T = T @ exp_motion(knee_axis, joint_arr[:, 2], xp=xp)
        T = T @ self._M0[None, :, :]
        return T

    """Inverse Kinematics Functions"""

    def inverse_kinematics(
        self, goal_foot_pos: ArrayLike, ref_actuator_pos: ArrayLike | None = None
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        ref_open_chain_pos = self.open_chain_pos_from_actuator(ref_actuator_pos) if ref_actuator_pos is not None else None
        open_chain_joint_pos, ik_error, out_of_workspace = self.inverse_kinematics_open_chain(
            goal_foot_pos, ref_open_chain_pos
        )
        actuator_joint_pos = self.actuator_pos_from_open_chain(open_chain_joint_pos)
        return actuator_joint_pos, ik_error, out_of_workspace

    def _select_and_finalize_ik(
        self,
        ik_solutions: ArrayLike,
        pos_arr: ArrayLike,
        out_of_workspace_branches: ArrayLike,
        ref_pos_arr: ArrayLike | None,
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        xp = self._xp
        batch_size = pos_arr.shape[0]

        # Evaluate FK error on raw candidates
        fk_pos = self.forward_kinematics_open_chain(ik_solutions.reshape(-1, 3)).reshape(batch_size, 8, 3)
        ik_errors = xp.norm(fk_pos - pos_arr[:, None, :], axis=2)

        # Select the best candidate
        if ref_pos_arr is not None:
            ref_pos = xp.asarray(ref_pos_arr)
            min_ik_error = xp.min_vals(ik_errors, axis=1, keepdims=True)
            valid_fk_mask = ik_errors <= (min_ik_error + 1e-4)

            ang_diff = self.angle_diff(ik_solutions, ref_pos[:, None, :], xp=xp)
            ref_pos_error = xp.norm(ang_diff, axis=2)

            masked_ref_pos_error = xp.where(
                valid_fk_mask,
                ref_pos_error,
                xp.full_like(ref_pos_error, float("inf")),
            )
            best_indices = xp.argmin(masked_ref_pos_error, axis=1)
        else:
            # When no ref_pos is provided, prefer physical knee solutions where sin(q3) <= 0 (i.e. q3 in [-pi, 0])
            within_q3_limit = xp.sin(ik_solutions[:, :, 2]) <= 1e-5
            penalized_ik_errors = xp.where(within_q3_limit, ik_errors, ik_errors + 100.0)
            best_indices = xp.argmin(penalized_ik_errors, axis=1)

        batch_indices = xp.arange(batch_size)
        best_solutions = ik_solutions[batch_indices, best_indices]
        best_errors = ik_errors[batch_indices, best_indices]
        out_of_workspace = xp.logical_or(
            out_of_workspace_branches[batch_indices, best_indices],
            best_errors > 1e-4,
        )

        # Convert ONLY the winning solution to the desired ranges at the very end
        best_solutions = self.format_joint_ranges(best_solutions)

        return xp.to_output(best_solutions), xp.to_output(best_errors), out_of_workspace

    def inverse_kinematics_open_chain(
        self, pos_tensor: ArrayLike, ref_pos_tensor: ArrayLike | None = None
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        xp = self._xp
        pos_arr = xp.asarray(pos_tensor)
        batch_size = pos_arr.shape[0]
        # There are totally 8 possible solutions
        ik_solutions = xp.zeros((batch_size, 8, 3))

        x = pos_arr[:, 0:1]
        y = pos_arr[:, 1:2]
        z = pos_arr[:, 2:3]

        R = x**2 + y**2 + z**2
        S = R - self.K

        # 1. Check if the goal position is out of workspace in the radial/q3 dimension (Delta_q3 < 0)
        raw_mns_square_sum = self.M**2 + self.N**2 - S**2
        out_of_workspace_q3 = raw_mns_square_sum < -1e-6

        # Clamp S to [-H, H] and mns_square_sum to >= 0 so out-of-workspace targets project onto the boundary
        S_clamped = xp.clip(S, min_val=-self.H, max_val=self.H)
        mns_square_sum = xp.clip(self.M**2 + self.N**2 - S_clamped**2, min_val=0.0)
        sqrt_mns = xp.sqrt(mns_square_sum)

        # Avoid catastrophic cancellation regardless of the sign of self.N
        if self.N >= 0:
            q3_1 = 2 * xp.atan2(self.N + sqrt_mns, self.M + S_clamped)
            q3_2 = 2 * xp.atan2(S_clamped - self.M, self.N + sqrt_mns)
        else:
            q3_1 = 2 * xp.atan2(S_clamped - self.M, self.N - sqrt_mns)
            q3_2 = 2 * xp.atan2(self.N - sqrt_mns, self.M + S_clamped)

        ik_solutions[:, 0:4, 2] = q3_1
        ik_solutions[:, 4:8, 2] = q3_2

        out_of_workspace_branches = xp.zeros((batch_size, 8), dtype=xp.bool_dtype)

        for offset, q3 in [(0, q3_1), (4, q3_2)]:
            # Solve for q2 and q1
            P = self.C * xp.cos(q3) + self.A * xp.sin(q3) + self.l
            Q = self.A * self.cos_beta * xp.cos(q3) - self.C * self.cos_beta * xp.sin(q3) + self.B * self.sin_beta
            U = self.A * self.sin_beta * xp.cos(q3) - self.C * self.sin_beta * xp.sin(q3) + self.D
            square_sum = y**2 + z**2 - U**2
            out_of_workspace_q12 = (square_sum < -1e-6)[:, 0]
            branch_out_of_ws = xp.logical_or(out_of_workspace_q3[:, 0], out_of_workspace_q12)
            out_of_workspace_branches[:, offset : offset + 4] = branch_out_of_ws[:, None]

            T = xp.sqrt(xp.clip(square_sum, min_val=0.0))

            q2_1 = xp.atan2(Q * x - P * T, P * x + Q * T)
            q2_2 = xp.atan2(Q * x + P * T, P * x - Q * T)
            q1_1 = xp.atan2(U * y + T * z, T * y - U * z)
            q1_2 = xp.atan2(U * y - T * z, -T * y - U * z)

            pairs = [(q1_1, q2_1), (q1_1, q2_2), (q1_2, q2_1), (q1_2, q2_2)]
            for i, (q1_cand, q2_cand) in enumerate(pairs):
                ik_solutions[:, offset + i, 0:1] = q1_cand
                ik_solutions[:, offset + i, 1:2] = q2_cand

        return self._select_and_finalize_ik(ik_solutions, pos_arr, out_of_workspace_branches, ref_pos_tensor)

    def format_joint_ranges(self, q: ArrayLike) -> ArrayLike:
        """Converts winning joint angles to their desired canonical ranges (modulo 2*pi)."""
        xp = self._xp
        q_out = xp.copy(q)
        # 1. q1 in [-pi, pi]
        q_out[:, 0] = xp.atan2(xp.sin(q[:, 0]), xp.cos(q[:, 0]))
        # 2. q2 in [-thigh_offset, -thigh_offset + 2*pi)
        q_out[:, 1] = xp.remainder(q[:, 1] + self.thigh_offset, 2 * pi) - self.thigh_offset
        # 3. q3 in [-pi, pi], mapping +pi to -pi so [-pi, 0] includes the -pi boundary
        q3_wrapped = xp.atan2(xp.sin(q[:, 2]), xp.cos(q[:, 2]))
        q_out[:, 2] = xp.where(q3_wrapped > pi - 1e-7, q3_wrapped - 2 * pi, q3_wrapped)
        return q_out

    @staticmethod
    def angle_diff(a: ArrayLike, b: ArrayLike, xp: Backend | None = None) -> ArrayLike:
        """Shortest angular difference in [-pi, pi] between two angles."""
        if xp is None:
            xp = infer_backend(a)
        diff = a - b
        return xp.atan2(xp.sin(diff), xp.cos(diff))

    """Jacobian Functions"""

    def actuator_jacobian(self, actuator_joint_pos: ArrayLike) -> ArrayLike:
        open_chain_joint_pos = self.open_chain_pos_from_actuator(actuator_joint_pos)
        # Get Jacobian
        open_chain_jacobian = self.analytic_jacobian_open_chain(open_chain_joint_pos=open_chain_joint_pos)
        velocity_mapping = self.velocity_mapping(actuator_joint_pos=actuator_joint_pos)
        return open_chain_jacobian @ velocity_mapping

    def actuator_jacobian_inverse(self, actuator_joint_pos: ArrayLike) -> ArrayLike:
        actuator_jacobian = self.actuator_jacobian(actuator_joint_pos)
        return self._xp.inv(actuator_jacobian)

    def body_jacobian_open_chain(self, open_chain_joint_pos: ArrayLike, translation_only: bool = True) -> ArrayLike:
        """Calculate the body Jacobian for the given open chain joint positions.

        Args:
            open_chain_joint_pos (ArrayLike): Open chain joint positions of shape (N, 3).
        """
        xp = self._xp
        joint_arr = xp.asarray(open_chain_joint_pos)
        batch_size = joint_arr.shape[0]
        body_jacobian = xp.zeros((batch_size, 6, 3))
        body_jacobian[:, :, 2] = self.knee_axis_b[None, :]
        T_theta3 = exp_motion(xp.broadcast_to(self.knee_axis_b[None, :], (batch_size, 6)), -joint_arr[:, 2], xp=xp)
        adjoint_theta3 = adjoint_transform(T_theta3, xp=xp)
        T_theta2 = exp_motion(xp.broadcast_to(self.thigh_axis_b[None, :], (batch_size, 6)), -joint_arr[:, 1], xp=xp)
        T_theta3_mul_T_theta2 = T_theta3 @ T_theta2
        adjoint_theta2_theta3 = adjoint_transform(T_theta3_mul_T_theta2, xp=xp)
        body_jacobian[:, :, 1] = (adjoint_theta3 @ self.thigh_axis_b[None, :, None])[:, :, 0]
        body_jacobian[:, :, 0] = (adjoint_theta2_theta3 @ self.hip_axis_b[None, :, None])[:, :, 0]
        if translation_only:
            body_jacobian = body_jacobian[:, 3:, :]  # Return only the translation part
        return body_jacobian

    def analytic_jacobian_open_chain(self, open_chain_joint_pos: ArrayLike) -> ArrayLike:
        """Calculate the analytic Jacobian for the given open chain joint positions.

        Args:
            open_chain_joint_pos (ArrayLike): Open chain joint positions of shape (N, 3).
        """
        body_jacobian = self.body_jacobian_open_chain(open_chain_joint_pos, translation_only=True)
        Rsb = self.forward_kinematics_open_chain_full(open_chain_joint_pos)[:, :3, :3]
        return Rsb @ body_jacobian

    """Velocity Kinematics Functions"""

    def forward_velocity_kinematics(self, actuator_joint_pos: ArrayLike, actuator_joint_vel: ArrayLike) -> ArrayLike:
        xp = self._xp
        pos_arr = xp.asarray(actuator_joint_pos)
        vel_arr = xp.asarray(actuator_joint_vel)
        actuator_jacobian = self.actuator_jacobian(pos_arr)
        # Calculate the end-effector velocity
        end_effector_vel_b = (actuator_jacobian @ vel_arr[:, :, None])[:, :, 0]
        return xp.to_output(end_effector_vel_b)

    def inverse_velocity_kinematics(self, goal_foot_vel: ArrayLike, actuator_joint_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        pos_arr = xp.asarray(actuator_joint_pos)
        vel_arr = xp.asarray(goal_foot_vel)
        inv_actuator_jacobian = self.actuator_jacobian_inverse(pos_arr)
        # Calculate the actuator joint velocity
        actuator_joint_vel = (inv_actuator_jacobian @ vel_arr[:, :, None])[:, :, 0]
        return xp.to_output(actuator_joint_vel)

    """Statics Functions"""

    def forward_statics(self, actuator_joint_pos: ArrayLike, actuator_joint_torque: ArrayLike) -> ArrayLike:
        xp = self._xp
        pos_arr = xp.asarray(actuator_joint_pos)
        torque_arr = xp.asarray(actuator_joint_torque)
        actuator_jacobian_inverse = self.actuator_jacobian_inverse(pos_arr)
        # Calculate the end-effector force
        end_effector_force = (xp.transpose_last2(actuator_jacobian_inverse) @ torque_arr[:, :, None])[:, :, 0]
        return xp.to_output(end_effector_force)

    def inverse_statics(self, actuator_joint_pos: ArrayLike, end_effector_force: ArrayLike) -> ArrayLike:
        xp = self._xp
        pos_arr = xp.asarray(actuator_joint_pos)
        force_arr = xp.asarray(end_effector_force)
        actuator_jacobian = self.actuator_jacobian(pos_arr)
        # Calculate the actuator joint torque
        actuator_torque = (xp.transpose_last2(actuator_jacobian) @ force_arr[:, :, None])[:, :, 0]
        return xp.to_output(actuator_torque)


class GeneralSphericalKinSolver(GeneralBennettKinSolver):
    def __init__(
        self,
        h,
        x0,
        y0,
        z0,
        alpha,
        thigh_offset=0.0,
        knee_offset=0.0,
        model_knee_offset=0.0,
        device: Any = None,
        dtype: Any = "float64",
        output_dtype: Any = "float32",
        backend: BackendName = "torch",
    ):
        self._xp = get_backend(backend=backend, device=device, dtype=dtype, output_dtype=output_dtype)
        self.backend = self._xp.name
        self.device = self._xp.device
        self.dtype = self._xp.dtype
        self.output_dtype = self._xp.output_dtype

        # Constant mechanism parameters
        self.alpha = alpha
        self.h = h
        self.thigh_offset = thigh_offset
        self.knee_offset = knee_offset
        self.model_knee_offset = model_knee_offset
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0

        # Initial transformation matrix
        self._M0 = self._xp.eye(4)
        self._M0[0, 3] = self.x0
        self._M0[1, 3] = self.y0
        self._M0[2, 3] = self.z0

        # Screw axes
        self.hip_axis = self._xp.array([1.0, 0.0, 0.0, 0.0, self.h, 0.0])  # Hip
        self.thigh_axis = self._xp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # Thigh
        self.knee_axis = self._xp.array([sin(self.alpha), 0.0, cos(self.alpha), 0.0, 0.0, 0.0])  # Knee

        # Calculate body screw axis
        self._M0_inv = self._xp.inv(self._M0)
        adj_M0_inv = adjoint_transform(self._M0_inv[None, :, :], xp=self._xp)[0]
        self.hip_axis_b = adj_M0_inv @ self.hip_axis
        self.thigh_axis_b = adj_M0_inv @ self.thigh_axis
        self.knee_axis_b = adj_M0_inv @ self.knee_axis

        # Constants for analytical ik
        self.A = self.x0 * cos(self.alpha) - self.z0 * sin(self.alpha)
        self.D = self.h - self.z0
        self.E = 2 * (self.x0 * cos(self.alpha) + self.D * sin(self.alpha))
        self.K = 2 * self.A**2 + self.x0**2 + self.y0**2 + self.D**2 - self.A * self.E
        self.M = -2 * self.A**2 + self.A * self.E
        self.N = 2 * self.A * self.y0 - self.y0 * self.E
        self.H = sqrt(self.M**2 + self.N**2)
        self.cos_alpha = cos(self.alpha)
        self.sin_alpha = sin(self.alpha)

    """Open Chain - Actuator Model Mapping Functions"""

    def actuator_pos_from_open_chain(self, open_chain_joint_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        actuator_pos = xp.copy(xp.asarray(open_chain_joint_pos))
        actuator_pos[:, 1] += self.thigh_offset
        # For calf joint, use spherical trigonometry to calculate the position
        theory_knee_pos = -actuator_pos[:, 2] + self.model_knee_offset
        X1 = self.sin_alpha**2 * xp.sin(theory_knee_pos)
        X2 = self.sin_alpha**2 * self.cos_alpha * (1 + xp.cos(theory_knee_pos))
        X3 = self.cos_alpha**3 - self.sin_alpha**2 * self.cos_alpha * xp.cos(theory_knee_pos) - self.cos_alpha
        theory_calf_pos = 2 * xp.atan((X1 + xp.sqrt(X1**2 + X2**2 - X3**2)) / (X2 - X3))
        model_calf = theory_calf_pos + self.knee_offset

        actuator_pos[:, 2] = -model_calf
        return actuator_pos

    def open_chain_pos_from_actuator(self, actuator_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        open_chain_pos = xp.copy(xp.asarray(actuator_pos))
        open_chain_pos[:, 1] -= self.thigh_offset
        # For knee joint, using spherical trigonometry to calculate the position
        theory_calf_pos = -open_chain_pos[:, 2] - self.knee_offset
        alpha13 = xp.acos(self.cos_alpha**2 + self.sin_alpha**2 * xp.cos(theory_calf_pos))
        gamma = xp.asin(xp.sin(theory_calf_pos) * self.sin_alpha / xp.sin(alpha13))
        theory_knee = pi - 2 * gamma
        model_knee = theory_knee - self.model_knee_offset
        open_chain_pos[:, 2] = -model_knee  # Minus sign to keep the same direction as in the open chain model
        return open_chain_pos

    def knee_pos_from_actuator(self, actuator_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        actuator_arr = xp.asarray(actuator_pos)
        theory_calf_pos = -actuator_arr[:, 2] - self.knee_offset
        alpha13 = xp.acos(self.cos_alpha**2 + self.sin_alpha**2 * xp.cos(theory_calf_pos))
        gamma = xp.asin(xp.sin(theory_calf_pos) * self.sin_alpha / xp.sin(alpha13))
        theory_knee = pi - 2 * gamma
        model_knee = theory_knee - self.model_knee_offset
        return -model_knee

    def velocity_mapping(self, actuator_joint_pos: ArrayLike) -> ArrayLike:
        xp = self._xp
        actuator_arr = xp.asarray(actuator_joint_pos)
        velocity_mapping = xp.zeros((actuator_arr.shape[0], 3, 3))
        velocity_mapping[:, 0, 0] = 1.0
        velocity_mapping[:, 1, 1] = 1.0

        theory_calf_pos = -actuator_arr[:, 2] - self.knee_offset
        sin_calf = xp.sin(theory_calf_pos)
        cos_calf = xp.cos(theory_calf_pos)

        g = self.cos_alpha**2 + self.sin_alpha**2 * cos_calf
        sin_acos_g = xp.sin(xp.acos(g))
        h = sin_calf * self.sin_alpha / sin_acos_g

        d_gamma_d_h = 1.0 / xp.sqrt(1 - h**2)
        d_h_d_theta = (
            -cos_calf * self.sin_alpha / sin_acos_g
            + sin_calf * (self.sin_alpha / sin_acos_g**2) * (g / xp.sqrt(1 - g**2)) * self.sin_alpha**2 * sin_calf
        )
        velocity_mapping[:, 2, 2] = 2 * d_gamma_d_h * d_h_d_theta

        return velocity_mapping

    def forward_kinematics_open_chain_full(self, span_tree_joint_pos: ArrayLike) -> ArrayLike:
        T = super().forward_kinematics_open_chain_full(span_tree_joint_pos)
        # Offset the z-axis translation by h
        T[:, 2, 3] -= self.h
        return T

    def inverse_kinematics_open_chain(
        self, pos_tensor: ArrayLike, ref_pos_tensor: ArrayLike | None = None
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        xp = self._xp
        pos_arr = xp.asarray(pos_tensor)
        batch_size = pos_arr.shape[0]
        # There are totally 8 possible solutions
        ik_solutions = xp.zeros((batch_size, 8, 3))

        x = pos_arr[:, 0:1]
        y = pos_arr[:, 1:2]
        z = pos_arr[:, 2:3]

        R = x**2 + y**2 + z**2
        S = R - self.K

        # 1. Check if the goal position is out of workspace in the radial/q3 dimension (Delta_q3 < 0)
        raw_mns_square_sum = self.M**2 + self.N**2 - S**2
        out_of_workspace_q3 = raw_mns_square_sum < -1e-6

        # Clamp S to [-H, H] and mns_square_sum to >= 0 so out-of-workspace targets project onto the boundary
        S_clamped = xp.clip(S, min_val=-self.H, max_val=self.H)
        mns_square_sum = xp.clip(self.M**2 + self.N**2 - S_clamped**2, min_val=0.0)
        sqrt_mns = xp.sqrt(mns_square_sum)

        # Avoid catastrophic cancellation regardless of the sign of self.N
        if self.N >= 0:
            q3_1 = 2 * xp.atan2(self.N + sqrt_mns, self.M + S_clamped)
            q3_2 = 2 * xp.atan2(S_clamped - self.M, self.N + sqrt_mns)
        else:
            q3_1 = 2 * xp.atan2(S_clamped - self.M, self.N - sqrt_mns)
            q3_2 = 2 * xp.atan2(self.N - sqrt_mns, self.M + S_clamped)

        ik_solutions[:, 0:4, 2] = q3_1
        ik_solutions[:, 4:8, 2] = q3_2

        out_of_workspace_branches = xp.zeros((batch_size, 8), dtype=xp.bool_dtype)

        for offset, q3 in [(0, q3_1), (4, q3_2)]:
            # Solve for q2 and q1
            cos_q3 = xp.cos(q3)
            sin_q3 = xp.sin(q3)
            P = self.cos_alpha * self.A * cos_q3 - self.cos_alpha * self.A + self.x0 - self.y0 * self.cos_alpha * sin_q3
            Q = -self.A * sin_q3 - self.y0 * cos_q3
            U = self.D - self.sin_alpha * self.A + self.sin_alpha * self.A * cos_q3 - self.y0 * self.sin_alpha * sin_q3
            square_sum = y**2 + z**2 - U**2
            out_of_workspace_q12 = (square_sum < -1e-6)[:, 0]
            branch_out_of_ws = xp.logical_or(out_of_workspace_q3[:, 0], out_of_workspace_q12)
            out_of_workspace_branches[:, offset : offset + 4] = branch_out_of_ws[:, None]

            T = xp.sqrt(xp.clip(square_sum, min_val=0.0))

            q2_1 = xp.atan2(Q * x - P * T, P * x + Q * T)
            q2_2 = xp.atan2(Q * x + P * T, P * x - Q * T)
            q1_1 = xp.atan2(U * y + T * z, T * y - U * z)
            q1_2 = xp.atan2(U * y - T * z, -T * y - U * z)

            pairs = [(q1_1, q2_1), (q1_1, q2_2), (q1_2, q2_1), (q1_2, q2_2)]
            for i, (q1_cand, q2_cand) in enumerate(pairs):
                ik_solutions[:, offset + i, 0:1] = q1_cand
                ik_solutions[:, offset + i, 1:2] = q2_cand

        return self._select_and_finalize_ik(ik_solutions, pos_arr, out_of_workspace_branches, ref_pos_tensor)
