from __future__ import annotations

import sys
from typing import Any, Literal, Sequence, Union

import numpy as np

BackendName = Literal["torch", "numpy"]


def _is_torch_tensor(x: Any) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def _normalize_dtype_name(dtype: Any) -> str:
    if dtype is None:
        return "float64"
    if isinstance(dtype, str):
        name = dtype.lower()
        if name.startswith("torch."):
            name = name.split(".", 1)[1]
        if name in ("float64", "double"):
            return "float64"
        if name in ("float32", "float"):
            return "float32"
        if name in ("bool", "bool_"):
            return "bool"
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    if dtype is float or dtype is np.float64 or dtype == np.dtype(np.float64):
        return "float64"
    if dtype is np.float32 or dtype == np.dtype(np.float32):
        return "float32"
    if dtype is bool or dtype is np.bool_ or dtype == np.dtype(np.bool_):
        return "bool"

    torch = sys.modules.get("torch")
    if torch is not None:
        if dtype == torch.float64:
            return "float64"
        if dtype == torch.float32:
            return "float32"
        if dtype == torch.bool:
            return "bool"

    raise ValueError(f"Unsupported dtype: {dtype!r}")


class NumpyBackend:
    """Thin backend wrapper around NumPy operations for kinematic solvers."""

    name: Literal["numpy"] = "numpy"

    def __init__(
        self,
        device: str | None = None,
        dtype: Any = "float64",
        output_dtype: Any = "float32",
    ) -> None:
        if device not in (None, "cpu"):
            raise ValueError(
                f"NumPy backend only supports CPU execution (device='cpu' or None), got device={device!r}."
            )
        self.device = "cpu"
        self.dtype = self._resolve_dtype(dtype)
        self.output_dtype = self._resolve_dtype(output_dtype)
        self.bool_dtype = np.bool_

    @staticmethod
    def _resolve_dtype(dtype: Any) -> np.dtype:
        name = _normalize_dtype_name(dtype)
        return {
            "float64": np.dtype(np.float64),
            "float32": np.dtype(np.float32),
            "bool": np.dtype(np.bool_),
        }[name]

    def asarray(self, x: Any, dtype: Any = None) -> np.ndarray:
        if _is_torch_tensor(x):
            raise TypeError(
                "Received a torch.Tensor for backend='numpy'. Convert with .detach().cpu().numpy() or use backend='torch'."
            )
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return np.asarray(x, dtype=target_dtype)

    def array(self, data: Any, dtype: Any = None) -> np.ndarray:
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return np.array(data, dtype=target_dtype)

    def to_output(self, x: np.ndarray) -> np.ndarray:
        return x.astype(self.output_dtype, copy=False)

    def to_dtype(self, x: np.ndarray, dtype: Any) -> np.ndarray:
        return x.astype(self._resolve_dtype(dtype), copy=False)

    def zeros(self, shape: tuple[int, ...] | int, dtype: Any = None) -> np.ndarray:
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return np.zeros(shape, dtype=target_dtype)

    def zeros_like(self, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def full_like(self, x: np.ndarray, fill_value: float) -> np.ndarray:
        return np.full_like(x, fill_value)

    def eye(self, n: int, dtype: Any = None) -> np.ndarray:
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return np.eye(n, dtype=target_dtype)

    def arange(self, n: int) -> np.ndarray:
        return np.arange(n)

    def copy(self, x: np.ndarray) -> np.ndarray:
        return x.copy()

    def abs(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def sin(self, x: np.ndarray) -> np.ndarray:
        return np.sin(x)

    def cos(self, x: np.ndarray) -> np.ndarray:
        return np.cos(x)

    def tan(self, x: np.ndarray) -> np.ndarray:
        return np.tan(x)

    def atan(self, x: np.ndarray) -> np.ndarray:
        return np.arctan(x)

    def atan2(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.arctan2(y, x)

    def asin(self, x: np.ndarray) -> np.ndarray:
        return np.arcsin(x)

    def acos(self, x: np.ndarray) -> np.ndarray:
        return np.arccos(x)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(x)

    def clip(self, x: np.ndarray, min_val: float | None = None, max_val: float | None = None) -> np.ndarray:
        return np.clip(x, min_val, max_val)

    def remainder(self, x: np.ndarray, y: float) -> np.ndarray:
        return np.remainder(x, y)

    def norm(self, x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
        return np.linalg.norm(x, axis=axis, keepdims=keepdims)

    def inv(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.inv(x)

    def cross(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.cross(a, b)

    def stack(self, arrays: Sequence[np.ndarray], axis: int = 0) -> np.ndarray:
        return np.stack(arrays, axis=axis)

    def cat(self, arrays: Sequence[np.ndarray], axis: int = 0) -> np.ndarray:
        return np.concatenate(arrays, axis=axis)

    def broadcast_to(self, x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        return np.broadcast_to(x, shape)

    def transpose_last2(self, x: np.ndarray) -> np.ndarray:
        return x.swapaxes(-2, -1)

    def logical_or(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.logical_or(a, b)

    def where(self, cond: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(cond, a, b)

    def min_vals(self, x: np.ndarray, axis: int = 1, keepdims: bool = True) -> np.ndarray:
        return np.min(x, axis=axis, keepdims=keepdims)

    def argmin(self, x: np.ndarray, axis: int = 1) -> np.ndarray:
        return np.argmin(x, axis=axis)


class TorchBackend:
    """Thin backend wrapper around PyTorch operations for kinematic solvers."""

    name: Literal["torch"] = "torch"

    def __init__(
        self,
        device: Any = None,
        dtype: Any = "float64",
        output_dtype: Any = "float32",
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for backend='torch'. Install torch or use backend='numpy'."
            ) from exc

        self._torch = torch
        self.device = "cuda" if device is None else device
        self.dtype = self._resolve_dtype(dtype)
        self.output_dtype = self._resolve_dtype(output_dtype)
        self.bool_dtype = torch.bool

    def _resolve_dtype(self, dtype: Any):
        name = _normalize_dtype_name(dtype)
        return {
            "float64": self._torch.float64,
            "float32": self._torch.float32,
            "bool": self._torch.bool,
        }[name]

    def asarray(self, x: Any, dtype: Any = None):
        if isinstance(x, np.ndarray):
            raise TypeError(
                "Received a numpy.ndarray for backend='torch'. Convert with torch.as_tensor(...) or use backend='numpy'."
            )
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        if isinstance(x, self._torch.Tensor):
            return x.to(device=self.device, dtype=target_dtype)
        return self._torch.as_tensor(x, device=self.device, dtype=target_dtype)

    def array(self, data: Any, dtype: Any = None):
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return self._torch.tensor(data, device=self.device, dtype=target_dtype)

    def to_output(self, x):
        return x.to(dtype=self.output_dtype)

    def to_dtype(self, x, dtype: Any):
        return x.to(dtype=self._resolve_dtype(dtype))

    def zeros(self, shape: tuple[int, ...] | int, dtype: Any = None):
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return self._torch.zeros(shape, device=self.device, dtype=target_dtype)

    def zeros_like(self, x):
        return self._torch.zeros_like(x)

    def full_like(self, x, fill_value: float):
        return self._torch.full_like(x, fill_value)

    def eye(self, n: int, dtype: Any = None):
        target_dtype = self.dtype if dtype is None else self._resolve_dtype(dtype)
        return self._torch.eye(n, device=self.device, dtype=target_dtype)

    def arange(self, n: int):
        return self._torch.arange(n, device=self.device)

    def copy(self, x):
        return x.clone()

    def abs(self, x):
        return self._torch.abs(x)

    def sin(self, x):
        return self._torch.sin(x)

    def cos(self, x):
        return self._torch.cos(x)

    def tan(self, x):
        return self._torch.tan(x)

    def atan(self, x):
        return self._torch.atan(x)

    def atan2(self, y, x):
        return self._torch.atan2(y, x)

    def asin(self, x):
        return self._torch.asin(x)

    def acos(self, x):
        return self._torch.acos(x)

    def sqrt(self, x):
        return self._torch.sqrt(x)

    def clip(self, x, min_val: float | None = None, max_val: float | None = None):
        return self._torch.clamp(x, min=min_val, max=max_val)

    def remainder(self, x, y: float):
        return self._torch.remainder(x, y)

    def norm(self, x, axis: int = -1, keepdims: bool = False):
        return self._torch.norm(x, dim=axis, keepdim=keepdims)

    def inv(self, x):
        return self._torch.linalg.inv(x)

    def cross(self, a, b):
        return self._torch.cross(a, b, dim=0)

    def stack(self, arrays: Sequence[Any], axis: int = 0):
        return self._torch.stack(list(arrays), dim=axis)

    def cat(self, arrays: Sequence[Any], axis: int = 0):
        return self._torch.cat(list(arrays), dim=axis)

    def broadcast_to(self, x, shape: tuple[int, ...]):
        return x.expand(shape)

    def transpose_last2(self, x):
        return x.transpose(-2, -1)

    def logical_or(self, a, b):
        return self._torch.logical_or(a, b)

    def where(self, cond, a, b):
        return self._torch.where(cond, a, b)

    def min_vals(self, x, axis: int = 1, keepdims: bool = True):
        return self._torch.min(x, dim=axis, keepdim=keepdims).values

    def argmin(self, x, axis: int = 1):
        return self._torch.argmin(x, dim=axis)


Backend = Union[NumpyBackend, TorchBackend]


def get_backend(
    backend: BackendName = "torch",
    device: Any = None,
    dtype: Any = "float64",
    output_dtype: Any = "float32",
) -> Backend:
    """Create a backend instance for either 'torch' or 'numpy'."""
    if backend == "numpy":
        return NumpyBackend(device=device, dtype=dtype, output_dtype=output_dtype)
    if backend == "torch":
        return TorchBackend(device=device, dtype=dtype, output_dtype=output_dtype)
    raise ValueError(f"Unsupported backend: {backend!r}. Expected 'torch' or 'numpy'.")


def infer_backend(x: Any) -> Backend:
    """Infer a backend instance from an existing NumPy array or PyTorch tensor."""
    if isinstance(x, np.ndarray):
        return NumpyBackend(device="cpu", dtype=x.dtype, output_dtype=x.dtype)
    if _is_torch_tensor(x):
        return TorchBackend(device=x.device, dtype=x.dtype, output_dtype=x.dtype)
    raise TypeError(f"Cannot infer backend from type {type(x).__name__}.")
