from __future__ import annotations

from typing import Any

import numpy as np

from physics.forcing import absorbed_power_w, gaussian_q_peak, gaussian_source_volume_cm3


def nearest_index(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(axis - float(value))))


def threshold_metrics(
    metrics: dict[str, Any],
    field: np.ndarray,
    axis: np.ndarray,
    spacing_cm: float,
    config: dict,
    threshold_c: float,
    time_s: int,
) -> None:
    mask = (float(config["tb_celsius"]) + field) >= threshold_c
    label = int(threshold_c)
    metrics[f"volume_{label}C_cm3_{time_s}s"] = float(np.count_nonzero(mask) * spacing_cm ** 3)
    if not np.any(mask):
        metrics[f"width_{label}C_x_cm_{time_s}s"] = 0.0
        metrics[f"length_{label}C_y_cm_{time_s}s"] = 0.0
        metrics[f"depth_{label}C_z_cm_{time_s}s"] = 0.0
        return
    x_indices, y_indices, z_indices = np.where(mask)
    metrics[f"width_{label}C_x_cm_{time_s}s"] = float(axis[x_indices.max()] - axis[x_indices.min()] + spacing_cm)
    metrics[f"length_{label}C_y_cm_{time_s}s"] = float(axis[y_indices.max()] - axis[y_indices.min()] + spacing_cm)
    metrics[f"depth_{label}C_z_cm_{time_s}s"] = float(axis[z_indices.max()] - axis[z_indices.min()] + spacing_cm)


def common_3d_metrics(
    u_final: np.ndarray,
    grid: dict,
    config: dict,
    model_name: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    axis = grid["axis"].astype(np.float64)
    spacing_cm = float(grid["spacing"])
    grid_size = len(axis)
    time_s = int(config["time_s"])
    values = u_final.reshape(-1)
    field = values.reshape((grid_size, grid_size, grid_size))
    points = grid["points"]

    source_x = float(config["source_x"])
    source_y = float(config["source_y"])
    source_z = float(config["source_z"])
    source_x_index = nearest_index(axis, source_x)
    source_y_index = nearest_index(axis, source_y)
    source_z_index = nearest_index(axis, source_z)
    left_x_index = nearest_index(axis, source_x - 1.5)
    right_x_index = nearest_index(axis, source_x + 1.5)

    peak_idx = int(np.nanargmax(values))

    metrics: dict[str, Any] = {
        "model": model_name,
        "problem": config["problem"],
        "spatial_dim": 3,
        "time_s": time_s,
        "grid_size": int(config["grid_size"]),
        "n_time_steps": int(config["n_time_steps"]),
        "dt_s": float(config["dt"]),
        "equation": "u_t - alpha*(u_xx+u_yy+u_zz) + beta_eff*u - q = 0",
        "alpha_cm2_per_s": float(config["alpha"]),
        "beta_per_s": float(config["beta"]),
        "perfusion_shutoff": bool(config.get("perfusion_shutoff", False)),
        "perfusion_shutoff_temp_c": float(config.get("perfusion_shutoff_temp_c", float("nan"))),
        "perfusion_shutoff_smoothing_c": float(config.get("perfusion_shutoff_smoothing_c", float("nan"))),
        "source_type": config.get("source_type"),
        "source_axis": "z",
        "source_x_cm": float(config["source_x"]),
        "source_y_cm": float(config["source_y"]),
        "source_z_cm": float(config["source_z"]),
        "source_z_min_cm": float(config["source_z_min"]),
        "source_z_max_cm": float(config["source_z_max"]),
        "source_length_cm": float(config["source_z_max"]) - float(config["source_z_min"]),
        "power_w": float(config["power_w"]),
        "power_absorption_fraction": float(config["power_absorption_fraction"]),
        "absorbed_power_w": absorbed_power_w(config),
        "source_kernel_volume_cm3": gaussian_source_volume_cm3(config),
        "q_normalization": "3d_volume",
        "q_peak_degC_per_s": gaussian_q_peak(config),
        "q_sigma_x_cm": float(config["q_sigma_x"]),
        "q_sigma_y_cm": float(config["q_sigma_y"]),
        "q_sigma_z_cm": float(config["q_sigma_z"]),
        "u_min_final": float(np.nanmin(values)),
        "u_max_final": float(np.nanmax(values)),
        f"peak_deltaT_{time_s}s": float(values[peak_idx]),
        f"peak_temperature_{time_s}s": float(float(config["tb_celsius"]) + values[peak_idx]),
        f"peak_location_{time_s}s_cm": points[peak_idx].astype(float).tolist(),
        f"center_deltaT_{time_s}s": float(field[source_x_index, source_y_index, source_z_index]),
        f"center_temperature_{time_s}s": float(
            float(config["tb_celsius"]) + field[source_x_index, source_y_index, source_z_index]
        ),
        f"left_1p5cm_deltaT_{time_s}s": float(field[left_x_index, source_y_index, source_z_index]),
        f"left_1p5cm_temperature_{time_s}s": float(
            float(config["tb_celsius"]) + field[left_x_index, source_y_index, source_z_index]
        ),
        f"right_1p5cm_deltaT_{time_s}s": float(field[right_x_index, source_y_index, source_z_index]),
        f"right_1p5cm_temperature_{time_s}s": float(
            float(config["tb_celsius"]) + field[right_x_index, source_y_index, source_z_index]
        ),
    }

    threshold_metrics(metrics, field, axis, spacing_cm, config, 50.0, time_s)
    threshold_metrics(metrics, field, axis, spacing_cm, config, 60.0, time_s)
    if extra:
        metrics.update(extra)
    return metrics
