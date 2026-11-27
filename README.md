# OverconstrainedKin (`ov_kin`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/17ucathft0o7IDp-F7B2NsSsWmq3Kh4eW?usp=sharing)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/NumPy-CPU%20Backend-013243.svg)](https://numpy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**`ov_kin`** is a batched, analytical kinematics, velocity, and statics solver for quadruped robots with **overconstrained robotic limbs**—including **Spatial Bennett 4-bar**, **Planar 4-bar**, and **Spherical 4-bar** linkages.

It supports **explicit backend selection** (`backend="numpy"` or `backend="torch"`):
- **NumPy Backend (`backend="numpy"`):** Lightweight, zero-PyTorch-dependency CPU execution with low per-call overhead—ideal for real-time robot control loops (`batch_size=1`), embedded computers, and the interactive 3D web visualizer (`app.py`).
- **PyTorch Backend (`backend="torch"`):** Batched tensor execution on **CPU or CUDA**—ideal for GPU-accelerated reinforcement learning environments (e.g., Isaac Lab / Isaac Gym) and autograd workflows.

By decoupling each closed-loop linkage into an equivalent open kinematic chain paired with an exact closed-form actuator-to-joint mapping, `ov_kin` achieves:
- **Zero-Iteration Analytical Inverse Kinematics (IK):** Evaluates all 8 geometric branches simultaneously in batched NumPy arrays or PyTorch tensors without numerical root-finding or GPU-CPU synchronization bottlenecks.
- **Graceful Out-of-Workspace Projection:** Automatically projects unreachable goal foot positions onto the closest reachable workspace boundary while returning an explicit `out_of_workspace` boolean mask and residual FK error.
- **Analytical Jacobians, Velocity Kinematics & Statics:** Closed-form body/spatial Jacobians, forward/inverse velocity kinematics, and forward/inverse statics (joint torque $\leftrightarrow$ foot force mapping).
- **Interactive 3D Web Visualizer (`Viser`):** Includes a browser-based 3D URDF playground (`app.py`) running on the NumPy backend with interactive 3D foot target gizmos and joint sliders.

---

## Supported Limb Morphologies

The repository includes pre-configured single-limb (`FL`) and full-quadruped (`FL, FR, RL, RR`) solvers for the **AsOverDogOpen** platform across three linkage morphologies:

| Morphology | Full-Robot Solver Class | Single-Limb (`FL`) Class | Config Class |
| :--- | :--- | :--- | :--- |
| **Bennett 4-Bar Linkage** | `AsOvDogOpenBennettSolver` | `AsOvDogOpenBennettFLSolver` | `GeneralBennettKinCfg` |
| **Planar 4-Bar Linkage** | `AsOvDogOpenPlanarSolver` | `AsOvDogOpenPlanarFLSolver` | `GeneralBennettKinCfg` ($\beta=0, \alpha=\pi$) |
| **Spherical 4-Bar Linkage** | `AsOvDogOpenSphericalSolver` | `AsOvDogOpenSphericalFLSolver` | `GeneralSphericalKinCfg` |

---

## Repository Structure

```text
OverconstrainedKin/
├── ov_kin/                             # Core Python package
│   ├── __init__.py                     # Public API exports
│   ├── backends.py                     # Switchable NumPy & PyTorch backend abstraction
│   ├── base_kinematics.py              # GeneralBennettKinSolver & GeneralSphericalKinSolver
│   ├── ov_robot_kinematics.py          # Multi-limb OvRobotKinSolver wrapper & dataclasses
│   └── as_over_dog_open_kinematics.py  # Pre-configured AsOverDog solvers (Bennett, Planar, Spherical)
├── examples/                           # Validation & usage examples (--backend numpy|torch)
│   ├── as_over_dog_open_bennett_solver.py
│   ├── as_over_dog_open_planar_solver.py
│   ├── as_over_dog_open_spherical_solver.py
│   └── create_bennett_robot_solver.py  # Custom robot configuration example
├── tests/                              # Unit & backend parity tests
│   └── test_backends.py
├── assets/                             # URDF descriptions & mesh directories
│   ├── AsOverDogOpenBennett.urdf
│   ├── AsOverDogOpenPlanar.urdf
│   ├── AsOverDogOpenSpherical.urdf
│   ├── meshes/                         # Visual .glb/.stl meshes
│   └── collision_meshes/               # Collision .stl meshes
├── app.py                              # Interactive 3D web visualizer (Viser + NumPy backend)
├── Dockerfile                          # Container spec for Hugging Face Spaces (NumPy backend)
├── requirements.txt                    # Dependencies for NumPy backend + 3D web visualizer
└── pyproject.toml                      # Package build configuration & optional extras
```

---

## Installation

Clone the repository first:

```bash
git clone https://github.com/bionicdl-sustech/OverconstrainedKin.git
cd OverconstrainedKin
```

Choose the installation option that matches your backend:

### 1. NumPy Backend Only (Recommended for CPU / Real-Time Control)
Installs `ov_kin` with only `numpy`—PyTorch is **not** required or imported when using `backend="numpy"`:

```bash
pip install -e .
```

### 2. PyTorch Backend (CPU / CUDA & RL Environments)
To enable `backend="torch"`:

- **If PyTorch is already installed** in your environment (e.g., Isaac Lab / Isaac Gym / Conda):
  ```bash
  pip install -e .
  ```
- **Or install `ov_kin` together with PyTorch:**
  ```bash
  pip install -e ".[torch]"
  ```
  *(If you need a specific CUDA build of PyTorch, install `torch` from [pytorch.org](https://pytorch.org/get-started/locally/) first, then run `pip install -e .`.)*

### 3. Interactive 3D Web Visualizer (`app.py`, NumPy Backend)
To run the interactive 3D URDF visualizer (`app.py`) on the lightweight NumPy backend:

```bash
pip install -r requirements.txt
pip install -e .
```

Or via `pyproject.toml` extras:

```bash
pip install -e ".[app]"      # NumPy backend + Viser 3D visualizer
pip install -e ".[all]"      # Both NumPy & PyTorch backends + Viser 3D visualizer
```

---

## Quick Start

All multi-limb solvers accept batched arrays (`np.ndarray` for `backend="numpy"`) or tensors (`torch.Tensor` for `backend="torch"`) of shape `(batch_size, num_limbs, 3)`:
- **Actuator order:** `[hip, thigh, calf]` in radians.
- **Foot position order:** `[x, y, z]` in meters (in the robot's `MainBody` frame).
- **Dtype specification:** `dtype` and `output_dtype` accept string names (`"float64"`, `"float32"`), NumPy dtypes (`np.float64`, `np.float32`), or PyTorch dtypes (`torch.float64`, `torch.float32`).

### 1. NumPy Backend (Fast CPU)

```python
import numpy as np
from ov_kin import AsOvDogOpenBennettSolver

solver = AsOvDogOpenBennettSolver(
    backend="numpy",
    dtype="float64",
    output_dtype="float32",
)

# Batch of 2 robots, 4 limbs [FL, FR, RL, RR], 3 joints [hip, thigh, calf]
actuator_pos = np.array([
    [[-0.67,  1.91, -0.74], [ 0.67, -1.91,  0.74], [ 0.67, -1.91,  0.74], [-0.67,  1.91, -0.74]],
    [[-0.50,  1.70, -0.90], [ 0.50, -1.70,  0.90], [ 0.50, -1.70,  0.90], [-0.50,  1.70, -0.90]],
], dtype=np.float64)

# 1. Forward Kinematics (Actuator Positions -> Foot Positions)
foot_pos = solver.fk(actuator_pos)  # np.ndarray of shape (2, 4, 3)

# 2. Inverse Kinematics (Goal Foot Positions + Reference Actuator Pos -> Actuator Positions)
solved_act_pos, ik_errors, out_of_workspace = solver.ik(
    foot_pos=foot_pos,
    ref_actuator_pos=actuator_pos,
)

# 3. Passive Knee Joint Angles for URDF Visualization
knee_pos = solver.knee_pos_from_actuator(actuator_pos, use_urdf_convention=True)

# 4. Analytical Jacobian, Velocity Kinematics & Statics
J = solver.J(actuator_pos)                 # Shape: (2, 4, 3, 3)
J_inv = solver.J_inverse(actuator_pos)     # Shape: (2, 4, 3, 3)

actuator_vel = np.zeros_like(actuator_pos)
foot_vel = solver.forward_velocity_kinematics(actuator_pos, actuator_vel)
recovered_act_vel = solver.inverse_velocity_kinematics(actuator_pos, foot_vel)

actuator_torque = np.ones_like(actuator_pos)
foot_force = solver.forward_statics(actuator_pos, actuator_torque)
recovered_torque = solver.inverse_statics(actuator_pos, foot_force)
```

### 2. PyTorch Backend (CPU / CUDA)

`backend="torch"` is the default for backward compatibility (`device=None` resolves to `"cuda"` for `"torch"` and `"cpu"` for `"numpy"`):

```python
import torch
from ov_kin import AsOvDogOpenBennettSolver

# Initialize full 4-limb solver (supports device="cuda" or "cpu")
solver = AsOvDogOpenBennettSolver(
    backend="torch",
    device="cpu",
    dtype=torch.float64,
    output_dtype=torch.float32,
)

actuator_pos = torch.tensor([
    [[-0.67,  1.91, -0.74], [ 0.67, -1.91,  0.74], [ 0.67, -1.91,  0.74], [-0.67,  1.91, -0.74]],
    [[-0.50,  1.70, -0.90], [ 0.50, -1.70,  0.90], [ 0.50, -1.70,  0.90], [-0.50,  1.70, -0.90]],
], dtype=torch.float64)

foot_pos = solver.fk(actuator_pos)
solved_act_pos, ik_errors, out_of_workspace = solver.ik(
    foot_pos=foot_pos.to(torch.float64),
    ref_actuator_pos=actuator_pos,
)
```

### 3. Running the Validation Examples & Tests

Each example script supports switching between `--backend numpy` (default) and `--backend torch`:

```bash
# Run with NumPy backend (CPU)
python examples/as_over_dog_open_bennett_solver.py --backend numpy
python examples/as_over_dog_open_planar_solver.py --backend numpy
python examples/as_over_dog_open_spherical_solver.py --backend numpy
python examples/create_bennett_robot_solver.py --backend numpy

# Run with PyTorch backend (CPU or CUDA)
python examples/as_over_dog_open_bennett_solver.py --backend torch --device cpu
python examples/as_over_dog_open_bennett_solver.py --backend torch --device cuda
```

Run the test suite with `pytest`:

```bash
pytest -v tests/test_backends.py
```

---

## Interactive 3D Web Visualizer

The repository includes an interactive 3D web application (`app.py`) powered by [Viser](https://viser.studio/) and the **NumPy backend**. Users can switch between the **Bennett**, **Planar**, and **Spherical** robot morphologies, drag 3D XYZ transform gizmos on each foot to test real-time IK, or adjust individual actuator sliders (`q1, q2, q3`) to inspect FK and closed-loop linkage motion.

1. Place the visual `.glb`/`.stl` mesh files into `assets/meshes/` (and optional collision meshes into `assets/collision_meshes/`).
2. Start the visualizer server:
   ```bash
   python app.py
   ```
3. Open **`http://localhost:7860`** in your browser.

*(The provided `Dockerfile` uses the lightweight NumPy backend with no PyTorch dependency for fast container builds and cloud deployment on Hugging Face Spaces.)*

---

## Custom Limb Morphologies & Parameter Identification (Coming Soon)

You can define custom overconstrained limb geometries using `GeneralBennettKinCfg`, `GeneralSphericalKinCfg`, and `RobotCfg` (see [`examples/create_bennett_robot_solver.py`](examples/create_bennett_robot_solver.py)):

```python
from math import pi
from ov_kin import OvRobotKinSolver, GeneralBennettKinCfg, RobotCfg

kin_cfg = GeneralBennettKinCfg(
    l=0.162,           # Linkage length [m]
    x0=0.377,          # Initial foot x position [m]
    y0=0.018,          # Initial foot y position [m]
    z0=0.070,          # Initial foot z position [m]
    zt=0.0746188,      # Knee joint origin z offset [m]
    beta=60 * pi / 180.0,
    alpha=120 * pi / 180.0,
    thigh_offset=0.0,
    knee_offset=0.0,
)
```

> 📌 **Note on Kinematic Parameter Identification:**  
> Detailed step-by-step instructions and scripts on how to extract and identify the kinematic parameters (`x0, y0, z0, zt, l, h, alpha, beta, thigh_offset, knee_offset, model_knee_offset`) directly from CAD / URDF models for different overconstrained limb morphologies will be provided in an upcoming update.

---

## License

This project is released under the [MIT License](LICENSE).
