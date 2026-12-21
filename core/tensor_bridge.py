from __future__ import annotations

from typing import Any

import numpy as np


def to_numpy(value: Any) -> np.ndarray:
    """Convert a torch.Tensor or array-like object into a float32 NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


def to_torch_tensor(array: np.ndarray) -> Any:
    """Convert a NumPy array into a contiguous float32 torch.Tensor (lazy torch import)."""
    import torch

    contiguous = np.ascontiguousarray(array, dtype=np.float32)
    return torch.from_numpy(contiguous)
