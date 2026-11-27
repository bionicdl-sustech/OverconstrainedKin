import argparse
from math import pi

import numpy as np

from ov_kin.ov_robot_kinematics import GeneralBennettKinCfg, OvRobotKinSolver, RobotCfg


def main():
    parser = argparse.ArgumentParser(description="Custom Bennett robot solver example")
    parser.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    parser.add_argument("--device", default=None, help="Device for torch backend (e.g. 'cpu' or 'cuda')")
    parser.add_argument("--num-samples", type=int, default=16384)
    args = parser.parse_args()

    custom_config = GeneralBennettKinCfg(
        l=0.162,
        x0=0.377,
        y0=0.018,
        z0=0.07,
        zt=0.0746188,
        beta=60 * pi / 180.0,
        alpha=120 * pi / 180.0,
    )

    custom_robot_cfg = RobotCfg(
        length=0.42,
        width=0.098,
        actuator_signs_list=[
            [1, 1, 1],  # FL
        ],
        foot_pos_signs_list=[
            [1, 1, 1],  # FL
        ],
    )

    hip_pos_range = [-pi, pi]
    thigh_pos_range = [0.0, 1.5 * pi]
    calf_pos_range = [-170 / 180 * pi, 0.0]
    noise_level = 0.0
    success_threshold = 1e-3
    joint_space_success_threshold = 1e-2

    if args.backend == "numpy":
        custom_robot_solver = OvRobotKinSolver(
            kin_cfg=custom_config,
            robot_cfg=custom_robot_cfg,
            backend="numpy",
            device=args.device,
            dtype="float64",
            output_dtype="float32",
        )
        rng = np.random.default_rng(0)
        actuator_pos_samples = np.stack(
            [
                rng.uniform(*hip_pos_range, size=args.num_samples),
                rng.uniform(*thigh_pos_range, size=args.num_samples),
                rng.uniform(*calf_pos_range, size=args.num_samples),
            ],
            axis=1,
        )[:, None, :]

        fk_result = custom_robot_solver.fk(actuator_pos_samples)
        print("Forward Kinematics Result:", fk_result[0])

        ref_actuator_pos_samples = actuator_pos_samples + rng.standard_normal(actuator_pos_samples.shape) * noise_level
        ref_actuator_pos_samples[:, :, 0] = np.clip(ref_actuator_pos_samples[:, :, 0], *hip_pos_range)
        ref_actuator_pos_samples[:, :, 1] = np.clip(ref_actuator_pos_samples[:, :, 1], *thigh_pos_range)
        ref_actuator_pos_samples[:, :, 2] = np.clip(ref_actuator_pos_samples[:, :, 2], *calf_pos_range)

        actuator_pos_result, ik_errors, out_of_workspace = custom_robot_solver.ik(
            fk_result.copy(), ref_actuator_pos_samples
        )
        print(f"Number of out of workspace solutions: {int(out_of_workspace.sum())} out of {args.num_samples}")
        print(f"Number of successful IK solutions: {int((ik_errors < success_threshold).sum())} out of {args.num_samples}")

        worst_case_index = int(ik_errors.argmax())
        print(f"Maximum IK error: {float(ik_errors.max())}")
        print(f"Actuator positions for worst case: {actuator_pos_samples[worst_case_index].squeeze()}")

        joint_space_errors = np.linalg.norm(actuator_pos_result - actuator_pos_samples, axis=-1).squeeze()
        print(
            f"Number of successful IK solutions in joint space: "
            f"{int((joint_space_errors < joint_space_success_threshold).sum())} out of {args.num_samples}"
        )
        joint_space_worst_case_index = int(joint_space_errors.argmax())
        print(f"Worst case solved actuator pos: {actuator_pos_result[joint_space_worst_case_index].squeeze()}")
        print(f"Worst case ground truth actuator pos: {actuator_pos_samples[joint_space_worst_case_index]}")

        worst_case_foot_pos = fk_result[joint_space_worst_case_index][None, :, :]
        worst_case_actuator_ref_pos = ref_actuator_pos_samples[joint_space_worst_case_index][None, :, :]
        worst_case_ik_result, _, _ = custom_robot_solver.ik(worst_case_foot_pos, worst_case_actuator_ref_pos)
        print("Worst case ik result:", worst_case_ik_result)
    else:
        import torch

        device = args.device or "cpu"
        custom_robot_solver = OvRobotKinSolver(
            kin_cfg=custom_config,
            robot_cfg=custom_robot_cfg,
            backend="torch",
            device=device,
            dtype=torch.float64,
            output_dtype=torch.float32,
        )
        hip_pos_samples = torch.empty(args.num_samples, device=device).uniform_(*hip_pos_range)
        thigh_pos_samples = torch.empty(args.num_samples, device=device).uniform_(*thigh_pos_range)
        calf_pos_samples = torch.empty(args.num_samples, device=device).uniform_(*calf_pos_range)
        actuator_pos_samples = torch.stack([hip_pos_samples, thigh_pos_samples, calf_pos_samples], dim=1).unsqueeze(1)

        fk_result = custom_robot_solver.fk(actuator_pos_samples)
        print("Forward Kinematics Result:", fk_result[0])

        ref_actuator_pos_samples = actuator_pos_samples + torch.randn_like(actuator_pos_samples) * noise_level
        ref_actuator_pos_samples[:, :, 0] = torch.clamp(ref_actuator_pos_samples[:, :, 0], *hip_pos_range)
        ref_actuator_pos_samples[:, :, 1] = torch.clamp(ref_actuator_pos_samples[:, :, 1], *thigh_pos_range)
        ref_actuator_pos_samples[:, :, 2] = torch.clamp(ref_actuator_pos_samples[:, :, 2], *calf_pos_range)

        actuator_pos_result, ik_errors, out_of_workspace = custom_robot_solver.ik(
            fk_result.clone(), ref_actuator_pos_samples
        )
        print(f"Number of out of workspace solutions: {out_of_workspace.sum().item()} out of {args.num_samples}")
        print(f"Number of successful IK solutions: {(ik_errors < success_threshold).sum().item()} out of {args.num_samples}")

        worst_case_index = ik_errors.argmax().item()
        print(f"Maximum IK error: {ik_errors.max().item()}")
        print(f"Actuator positions for worst case: {actuator_pos_samples[worst_case_index].squeeze()}")

        joint_space_errors = torch.norm(actuator_pos_result - actuator_pos_samples, dim=-1).squeeze()
        print(
            f"Number of successful IK solutions in joint space: "
            f"{(joint_space_errors < joint_space_success_threshold).sum().item()} out of {args.num_samples}"
        )
        joint_space_worst_case_index = joint_space_errors.argmax().item()
        print(f"Worst case solved actuator pos: {actuator_pos_result[joint_space_worst_case_index].squeeze()}")
        print(f"Worst case ground truth actuator pos: {actuator_pos_samples[joint_space_worst_case_index]}")

        worst_case_foot_pos = fk_result[joint_space_worst_case_index].unsqueeze(0)
        worst_case_actuator_ref_pos = ref_actuator_pos_samples[joint_space_worst_case_index].unsqueeze(0)
        worst_case_ik_result, _, _ = custom_robot_solver.ik(worst_case_foot_pos, worst_case_actuator_ref_pos)
        print("Worst case ik result:", worst_case_ik_result)


if __name__ == "__main__":
    main()
