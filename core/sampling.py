from __future__ import annotations

import numpy as np


def build_grid(config: dict) -> dict[str, np.ndarray]:
    grid_size = int(config["grid_size"])
    domain_min = float(config["domain_min"])
    domain_max = float(config["domain_max"])
    axis = np.linspace(domain_min, domain_max, grid_size, dtype=np.float32)
    spacing = float(domain_max - domain_min) / float(grid_size - 1)

    source_x = float(config["source_x"])
    source_y = float(config["source_y"])
    source_z = float(config["source_z"])
    z_min = float(config["source_z_min"])
    z_max = float(config["source_z_max"])
    sigma_x = float(config["q_sigma_x"])
    sigma_y = float(config["q_sigma_y"])
    sigma_z = float(config["q_sigma_z"])

    grid_x, grid_y, grid_z = np.meshgrid(axis, axis, axis, indexing="ij")
    points = np.stack(
        [grid_x.reshape(-1), grid_y.reshape(-1), grid_z.reshape(-1)],
        axis=-1,
    ).astype(np.float32)

    boundary = (
        np.isclose(grid_x, axis[0]) | np.isclose(grid_x, axis[-1]) |
        np.isclose(grid_y, axis[0]) | np.isclose(grid_y, axis[-1]) |
        np.isclose(grid_z, axis[0]) | np.isclose(grid_z, axis[-1])
    ).reshape(-1)

    center = np.asarray([source_x, source_y, source_z], dtype=np.float32)
    source_distance = np.linalg.norm(points - center[None, :], axis=1)
    source_idx = int(np.argmin(source_distance))

    z_distance_to_segment = np.maximum(z_min - grid_z, 0.0) + np.maximum(grid_z - z_max, 0.0)
    source_region_mask = (
        ((grid_x - source_x) / sigma_x) ** 2
        + ((grid_y - source_y) / sigma_y) ** 2
        + (z_distance_to_segment / sigma_z) ** 2
    ) <= 9.0
    source_indices = np.where(source_region_mask.reshape(-1))[0].astype(np.int64)
    fixed_monitor_points = np.asarray(
        [
            [5.0, 5.0, 5.0],
            [4.9, 5.0, 5.0],
            [5.1, 5.0, 5.0],
            [5.0, 4.9, 5.0],
            [5.0, 5.1, 5.0],
            [5.0, 5.0, 4.9],
            [5.0, 5.0, 5.1],
            [3.5, 5.0, 5.0],
            [6.5, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    fixed_monitor_indices = np.asarray(
        [int(np.argmin(np.linalg.norm(points - point[None, :], axis=1))) for point in fixed_monitor_points],
        dtype=np.int64,
    )

    return {
        "axis": axis,
        "xyz": points,
        "points": points,
        "shape": (grid_size, grid_size, grid_size),
        "spacing": spacing,
        "boundary_mask": boundary.astype(bool),
        "interior_mask": (~boundary).astype(bool),
        "source_idx": source_idx,
        "source_xyz": points[source_idx].astype(np.float32),
        "source_point": points[source_idx].astype(np.float32),
        "source_indices": source_indices,
        "source_region_mask": source_region_mask.reshape(-1).astype(bool),
        "source_distance": source_distance.astype(np.float32),
        "fixed_monitor_points": fixed_monitor_points,
        "fixed_monitor_indices": np.unique(fixed_monitor_indices),
    }


def sample_spatial_indices(grid: dict, config: dict, random_generator: np.random.Generator) -> np.ndarray:
    interior_indices = np.where(grid["interior_mask"])[0]
    batch_size = int(config["spatial_batch_size"])

    fixed_indices = np.asarray([], dtype=np.int64)
    if bool(config.get("include_fixed_monitor_points", True)):
        fixed_indices = np.asarray(grid.get("fixed_monitor_indices", []), dtype=np.int64)

    if bool(config.get("source_always_in_batch", True)):
        source_indices = grid.get("source_indices", None)
        if source_indices is None or len(source_indices) == 0:
            source_indices = np.asarray([int(grid["source_idx"])], dtype=np.int64)

        n_source_points = max(1, int(round(batch_size * float(config.get("source_ratio", 0.25)))))
        n_background_points = max(0, batch_size - n_source_points - len(fixed_indices))

        source_sample = random_generator.choice(
            source_indices,
            size=n_source_points,
            replace=len(source_indices) < n_source_points,
        ).astype(np.int64)
        background_sample = random_generator.choice(
            interior_indices,
            size=n_background_points,
            replace=interior_indices.size < n_background_points,
        ).astype(np.int64)

        selected_indices = np.unique(np.concatenate([fixed_indices, source_sample, background_sample]))
        if len(selected_indices) < batch_size:
            n_extra = batch_size - len(selected_indices)
            extra_sample = random_generator.choice(
                interior_indices,
                size=n_extra,
                replace=interior_indices.size < n_extra,
            ).astype(np.int64)
            selected_indices = np.unique(np.concatenate([selected_indices, extra_sample]))
        random_generator.shuffle(selected_indices)
        return selected_indices[:batch_size]

    n_background_points = max(0, batch_size - len(fixed_indices))
    background_sample = random_generator.choice(
        interior_indices,
        size=n_background_points,
        replace=interior_indices.size < n_background_points,
    ).astype(np.int64)
    selected_indices = np.unique(np.concatenate([fixed_indices, background_sample]))
    random_generator.shuffle(selected_indices)
    return selected_indices[:batch_size]
