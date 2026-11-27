from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, List, Literal, Union

import numpy as np

from ov_kin.backends import BackendName
from ov_kin.base_kinematics import GeneralBennettKinSolver, GeneralSphericalKinSolver

if TYPE_CHECKING:
    import torch

ArrayLike = Union[np.ndarray, "torch.Tensor"]


@dataclass
class GeneralBennettKinCfg:
    l: float  # Linkage length between thigh and knee joint axis
    x0: float  # x pos of foot in initial configuration
    y0: float  # y pos of foot in initial configuration
    z0: float  # z pos of foot in initial configuration
    zt: float  # z position of the knee joint origin
    beta: float  # Bennett linkage beta in radians
    alpha: float  # Bennett linkage alpha in radians

    thigh_offset: float = 0.0  # Offset of the thigh joint axis from the knee joint axis along the knee joint axis
    knee_offset: float = 0.0  # Offset of the knee joint axis from the hip joint axis along the hip joint axis


@dataclass
class GeneralSphericalKinCfg:
    h: float  # Linkage length between thigh and knee joint axis
    x0: float  # x pos of foot in initial configuration
    y0: float  # y pos of foot in initial configuration
    z0: float  # z pos of foot in initial configuration
    alpha: float  # Bennett linkage alpha in radians

    thigh_offset: float = 0.0  # Offset of the thigh joint axis from the knee joint axis along the knee joint axis
    knee_offset: float = 0.0  # Offset of the knee joint axis from the hip joint axis along the hip joint axis
    model_knee_offset: float = 0.0  # Offset of the knee joint axis from the hip joint axis along the hip joint axis used in the kinematic model


@dataclass
class RobotCfg:
    length: float  # Length of the robot body, i.e. distance between the thigh/calf joints of the front and rear limbs
    width: float  # Width of the robot body, i.e. distance between the hip joints of the left and right limbs

    actuator_signs_list: List[List[Literal[-1, 1]]]  # List of joint signs for each joint in the limb
    foot_pos_signs_list: List[List[Literal[-1, 1]]]  # List of foot position signs for each joint in the limb


class OvRobotKinSolver:
    def __init__(
        self,
        kin_cfg: GeneralBennettKinCfg | GeneralSphericalKinCfg,
        robot_cfg: RobotCfg,
        device: Any = None,
        dtype: Any = "float64",
        output_dtype: Any = "float32",
        backend: BackendName = "torch",
    ):
        self._kin_cfg = kin_cfg
        self._robot_cfg = robot_cfg

        # Determine if the solver is spherical or not
        self._is_spherical = isinstance(kin_cfg, GeneralSphericalKinCfg)

        # Create solver
        if self._is_spherical:
            self._kin_solver = GeneralSphericalKinSolver(
                **asdict(kin_cfg),
                device=device,
                dtype=dtype,
                output_dtype=output_dtype,
                backend=backend,
            )
        else:
            self._kin_solver = GeneralBennettKinSolver(
                **asdict(kin_cfg),
                device=device,
                dtype=dtype,
                output_dtype=output_dtype,
                backend=backend,
            )

        self._xp = self._kin_solver._xp
        self._backend = self._xp.name
        self._device = self._xp.device
        self._dtype = self._xp.dtype
        self._output_dtype = self._xp.output_dtype

        # Check that the number of limbs is consistent with the robot configuration
        assert len(robot_cfg.actuator_signs_list) == len(robot_cfg.foot_pos_signs_list), (
            "The number of actuator signs must match the number of foot position signs."
        )

        # Check if length of actuator_signs_list and foot_pos_signs_list are 3
        for actuator_sign, foot_pos_sign in zip(robot_cfg.actuator_signs_list, robot_cfg.foot_pos_signs_list):
            assert len(actuator_sign) == 3, "Each actuator sign list must have length 3."
            assert len(foot_pos_sign) == 3, "Each foot position sign list must have length 3."

        self.__num_limbs = len(self._robot_cfg.actuator_signs_list)

        self.__single_batch_actuator_signs = self._xp.array(self._robot_cfg.actuator_signs_list)[None, :, :]
        self.__single_batch_foot_pos_signs = self._xp.array(self._robot_cfg.foot_pos_signs_list)[None, :, :]
        foot_pos_offset = self._xp.broadcast_to(
            self._xp.array([[[self._robot_cfg.length / 2.0, self._robot_cfg.width / 2.0, 0.0]]]),
            (1, self.__num_limbs, 3),
        )
        # The foot position offset is the same for all limbs, but the signs are different
        self.__foot_pos_offset = foot_pos_offset * self.__single_batch_foot_pos_signs

    def _validate_limb_input(self, arr: ArrayLike, name: str) -> ArrayLike:
        arr = self._xp.asarray(arr)
        assert arr.shape[-1] == 3, f"The last dimension of {name} must be 3."
        assert arr.shape[1] == self.__num_limbs, f"The second dimension of {name} must be {self.__num_limbs}."
        return arr

    def _actuator_pos_to_batch(self, actuator_pos: ArrayLike) -> ArrayLike:
        """
        Convert actuator positions to a batch of actuator positions of all limbs.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size*num_limbs, 3).
        """
        actuator_pos = actuator_pos * self.__single_batch_actuator_signs
        return actuator_pos.reshape(-1, 3)

    def _foot_pos_to_batch(self, foot_pos: ArrayLike) -> ArrayLike:
        """
        Convert foot positions to a batch of foot positions of all limbs.

        Args:
            foot_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size*num_limbs, 3).
        """
        foot_pos = foot_pos - self.__foot_pos_offset
        foot_pos = foot_pos * self.__single_batch_foot_pos_signs
        return foot_pos.reshape(-1, 3)

    def _foot_vel_force_to_batch(self, foot_vel_force: ArrayLike) -> ArrayLike:
        """
        Convert foot velocities or forces to a batch of foot velocities or forces of all limbs.

        Args:
            foot_vel_force (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size*num_limbs, 3).
        """
        foot_vel_force = foot_vel_force * self.__single_batch_foot_pos_signs
        return foot_vel_force.reshape(-1, 3)

    def _recover_batched_foot_pos(self, foot_pos: ArrayLike) -> ArrayLike:
        """
        Recover the original shape of foot positions from a batch of foot positions of all limbs.

        Args:
            foot_pos (ArrayLike): Array of shape (batch_size*num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        reshaped_foot_pos = foot_pos.reshape(-1, self.__num_limbs, 3)
        reshaped_foot_pos = reshaped_foot_pos * self.__single_batch_foot_pos_signs
        reshaped_foot_pos = reshaped_foot_pos + self.__foot_pos_offset
        return self._xp.to_dtype(reshaped_foot_pos, self._dtype)

    def _recover_batched_foot_vel_force(self, foot_vel_force: ArrayLike) -> ArrayLike:
        """
        Recover the original shape of foot velocities or forces from a batch of foot velocities or forces of all limbs.

        Args:
            foot_vel_force (ArrayLike): Array of shape (batch_size*num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        reshaped_foot_vel_force = foot_vel_force.reshape(-1, self.__num_limbs, 3)
        reshaped_foot_vel_force = reshaped_foot_vel_force * self.__single_batch_foot_pos_signs
        return self._xp.to_dtype(reshaped_foot_vel_force, self._dtype)

    def _recover_batched_actuator_pos(self, actuator_pos: ArrayLike) -> ArrayLike:
        """
        Recover the original shape of actuator positions from a batch of actuator positions of all limbs.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size*num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        reshaped_actuator_pos = actuator_pos.reshape(-1, self.__num_limbs, 3)
        reshaped_actuator_pos = reshaped_actuator_pos * self.__single_batch_actuator_signs
        return self._xp.to_dtype(reshaped_actuator_pos, self._dtype)

    def knee_pos_from_actuator(self, actuator_pos: ArrayLike, use_urdf_convention: bool = True) -> ArrayLike:
        """
        Get knee joint positions from actuator positions.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).
            use_urdf_convention (bool): urdf file assumes all knee joint positions to be non-negative.
                If True, returns flattened non-negative knee angles of shape (batch_size * num_limbs,).

        Returns:
            ArrayLike: Knee joint positions.
        """
        actuator_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        batched_actuator_pos = self._actuator_pos_to_batch(actuator_arr)
        batched_knee_pos = self._kin_solver.knee_pos_from_actuator(batched_actuator_pos)
        if not use_urdf_convention:
            knee_pos = batched_knee_pos.reshape(-1, self.__num_limbs) * self.__single_batch_actuator_signs[:, :, 2]
            return self._xp.to_output(knee_pos[:, :, None])
        return self._xp.abs(batched_knee_pos)

    def fk(self, actuator_pos: ArrayLike) -> ArrayLike:
        """
        Compute the forward kinematics of the robot given the actuator positions.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3) representing the foot positions for each limb.
        """
        actuator_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        batched_actuator_pos = self._actuator_pos_to_batch(actuator_arr)
        foot_positions = self._kin_solver.forward_kinematics(batched_actuator_pos)
        foot_positions = self._recover_batched_foot_pos(foot_positions)
        return self._xp.to_output(foot_positions)

    def ik(self, foot_pos: ArrayLike, ref_actuator_pos: ArrayLike | None = None) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        """
        Compute the inverse kinematics of the robot given the foot positions and reference actuator positions.

        Args:
            foot_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).
            ref_actuator_pos (ArrayLike | None): Array of shape (batch_size, num_limbs, 3).

        Returns:
            tuple[ArrayLike, ArrayLike, ArrayLike]: Computed actuator positions (batch_size, num_limbs, 3),
            IK errors (batch_size, num_limbs), and out_of_workspace flags (batch_size, num_limbs).
        """
        foot_arr = self._validate_limb_input(foot_pos, "foot_pos")
        batched_foot_pos = self._foot_pos_to_batch(foot_arr)

        if ref_actuator_pos is not None:
            ref_arr = self._validate_limb_input(ref_actuator_pos, "ref_actuator_pos")
            batched_ref_actuator_pos = self._actuator_pos_to_batch(ref_arr)
        else:
            batched_ref_actuator_pos = None

        actuator_positions, ik_errors, out_of_workspace = self._kin_solver.inverse_kinematics(
            batched_foot_pos, batched_ref_actuator_pos
        )
        actuator_positions = self._recover_batched_actuator_pos(actuator_positions)

        return (
            self._xp.to_output(actuator_positions),
            self._xp.to_output(ik_errors.reshape(-1, self.__num_limbs)),
            out_of_workspace.reshape(-1, self.__num_limbs),
        )

    def J(self, actuator_pos: ArrayLike) -> ArrayLike:
        """
        Compute the analytical Jacobian of the robot given the actuator positions.
        IMPORTANT NOTE: analytical Jacobian is not the same as the geometric Jacobian!

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3, 3) representing the Jacobian for each limb.
        """
        actuator_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        batched_actuator_pos = self._actuator_pos_to_batch(actuator_arr)
        jacobian = self._kin_solver.actuator_jacobian(batched_actuator_pos)
        jacobian = jacobian.reshape(-1, self.__num_limbs, 3, 3)
        return self._xp.to_output(jacobian)

    def J_inverse(self, actuator_pos: ArrayLike) -> ArrayLike:
        """
        Compute the inverse of the analytical Jacobian of the robot given the actuator positions.
        IMPORTANT NOTE: analytical Jacobian is not the same as the geometric Jacobian!

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3, 3) representing the inverse Jacobian for each limb.
        """
        actuator_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        batched_actuator_pos = self._actuator_pos_to_batch(actuator_arr)
        jacobian_inverse = self._kin_solver.actuator_jacobian_inverse(batched_actuator_pos)
        jacobian_inverse = jacobian_inverse.reshape(-1, self.__num_limbs, 3, 3)
        return self._xp.to_output(jacobian_inverse)

    def forward_velocity_kinematics(self, actuator_pos: ArrayLike, actuator_vel: ArrayLike) -> ArrayLike:
        """
        Compute the forward velocity kinematics of the robot given the actuator positions and velocities.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).
            actuator_vel (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        pos_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        vel_arr = self._validate_limb_input(actuator_vel, "actuator_vel")
        batched_actuator_pos = self._actuator_pos_to_batch(pos_arr)
        batched_actuator_vel = self._actuator_pos_to_batch(vel_arr)
        forward_velocity = self._kin_solver.forward_velocity_kinematics(batched_actuator_pos, batched_actuator_vel)
        forward_velocity = self._recover_batched_foot_vel_force(forward_velocity)
        return self._xp.to_output(forward_velocity)

    def inverse_velocity_kinematics(self, actuator_pos: ArrayLike, foot_vel: ArrayLike) -> ArrayLike:
        """
        Compute the inverse velocity kinematics of the robot given the actuator positions and foot velocities.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).
            foot_vel (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        pos_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        vel_arr = self._validate_limb_input(foot_vel, "foot_vel")
        batched_actuator_pos = self._actuator_pos_to_batch(pos_arr)
        batched_foot_vel = self._foot_vel_force_to_batch(vel_arr)
        inverse_velocity = self._kin_solver.inverse_velocity_kinematics(batched_foot_vel, batched_actuator_pos)
        inverse_velocity = self._recover_batched_actuator_pos(inverse_velocity)
        return self._xp.to_output(inverse_velocity)

    def forward_statics(self, actuator_pos: ArrayLike, actuator_force: ArrayLike) -> ArrayLike:
        """
        Compute the forward statics of the robot given the actuator positions and forces.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).
            actuator_force (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        pos_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        force_arr = self._validate_limb_input(actuator_force, "actuator_force")
        batched_actuator_pos = self._actuator_pos_to_batch(pos_arr)
        batched_actuator_force = self._actuator_pos_to_batch(force_arr)
        forward_statics = self._kin_solver.forward_statics(batched_actuator_pos, batched_actuator_force)
        forward_statics = self._recover_batched_foot_vel_force(forward_statics)
        return self._xp.to_output(forward_statics)

    def inverse_statics(self, actuator_pos: ArrayLike, foot_force: ArrayLike) -> ArrayLike:
        """
        Compute the inverse statics of the robot given the actuator positions and foot forces.

        Args:
            actuator_pos (ArrayLike): Array of shape (batch_size, num_limbs, 3).
            foot_force (ArrayLike): Array of shape (batch_size, num_limbs, 3).

        Returns:
            ArrayLike: Array of shape (batch_size, num_limbs, 3).
        """
        pos_arr = self._validate_limb_input(actuator_pos, "actuator_pos")
        force_arr = self._validate_limb_input(foot_force, "foot_force")
        batched_actuator_pos = self._actuator_pos_to_batch(pos_arr)
        batched_foot_force = self._foot_vel_force_to_batch(force_arr)
        inverse_statics = self._kin_solver.inverse_statics(batched_actuator_pos, batched_foot_force)
        inverse_statics = self._recover_batched_actuator_pos(inverse_statics)
        return self._xp.to_output(inverse_statics)
