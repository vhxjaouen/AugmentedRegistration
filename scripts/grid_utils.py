"""Shared grid resampling and Jacobian folding-rate helpers."""

import numpy as np
from scipy import ndimage


def compute_folding_rate(dvf_voxel: np.ndarray) -> float:
    """Fraction of voxels with det(I + du/dx) <= 0. Displacement in voxel units."""
    grads = [np.gradient(dvf_voxel[..., i]) for i in range(3)]
    gx, gy, gz = grads[0], grads[1], grads[2]
    det = (
        (1.0 + gx[0]) * ((1.0 + gy[1]) * (1.0 + gz[2]) - gy[2] * gz[1])
        - gx[1] * (gy[0] * (1.0 + gz[2]) - gy[2] * gz[0])
        + gx[2] * (gy[0] * gz[1] - gy[1] * gz[0])
    )
    return float((det <= 0.0).mean())


def resample_center(arr: np.ndarray, src_spacing, dst_shape, dst_spacing, order: int = 1) -> np.ndarray:
    """Resample a 3D volume or 4D (X,Y,Z,C) field to a new grid, center-aligned in physical space."""
    src_shape = np.array(arr.shape[:3], dtype=np.float32)
    dst_shape_arr = np.array(dst_shape, dtype=np.float32)
    src_sp = np.asarray(src_spacing, dtype=np.float32)
    dst_sp = np.asarray(dst_spacing, dtype=np.float32)
    idx = [np.arange(int(n), dtype=np.float32) for n in dst_shape_arr]
    g = np.meshgrid(*idx, indexing="ij")
    coords = [
        ((g[a] - (dst_shape_arr[a] - 1.0) / 2.0) * dst_sp[a]) / src_sp[a] + (src_shape[a] - 1.0) / 2.0
        for a in range(3)
    ]
    if arr.ndim == 4:
        return np.stack(
            [ndimage.map_coordinates(arr[..., c], coords, order=order, mode="nearest") for c in range(arr.shape[3])],
            axis=-1,
        )
    return ndimage.map_coordinates(arr, coords, order=order, mode="nearest")
