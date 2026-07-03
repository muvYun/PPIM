from __future__ import annotations

import numpy as np


def build_sliding_starts(config: dict) -> np.ndarray:
    return np.arange(int(config["start_min"]), int(config["start_max"]) + 1, dtype=np.int64)


def normalize_coords(coords_phys: np.ndarray, config: dict) -> np.ndarray:
    spatial_dim = int(config["spatial_dim"])
    coords_normalized = coords_phys.astype(np.float32).copy()
    coords_normalized[..., :spatial_dim] /= float(config["space_scale_cm"])
    coords_normalized[..., spatial_dim:spatial_dim + 1] /= float(config["time_scale_s"])
    return coords_normalized


def build_coords_seq(spatial_points: np.ndarray, starts: np.ndarray, config: dict) -> np.ndarray:
    """Build physical -> normalized sequence coordinates.

    Output last dim: (x, y, z, t).
    Shape: (Npoints*Nstart, L, 4).
    """
    spatial_dim = int(config["spatial_dim"])
    sequence_length = int(config["num_step"])
    time_step_s = float(config["dt"])
    sequence_times = (
        starts.astype(np.float32)[:, None]
        + time_step_s * np.arange(sequence_length, dtype=np.float32)[None, :]
    )
    n_points = spatial_points.shape[0]
    n_starts = starts.shape[0]
    coords = np.zeros((n_points, n_starts, sequence_length, spatial_dim + 1), dtype=np.float32)
    coords[..., :spatial_dim] = spatial_points[:, None, None, :]
    coords[..., spatial_dim] = sequence_times[None, :, :]
    coords = coords.reshape(n_points * n_starts, sequence_length, spatial_dim + 1)
    return normalize_coords(coords, config)
