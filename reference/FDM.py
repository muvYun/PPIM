from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from core.metrics import common_3d_metrics
from physics.forcing import absorbed_power_w, gaussian_q_peak, gaussian_source_volume_cm3


def build_axis(config: dict) -> tuple[np.ndarray, float]:
    grid_size = int(config["grid_size"])
    axis = np.linspace(float(config["domain_min"]), float(config["domain_max"]), grid_size, dtype=np.float64)
    return axis, float(axis[1] - axis[0])


def output_dir(config: dict, model_name: str) -> Path:
    tag = config.get("output_tag")
    folder = f"{model_name}_{tag}" if tag else model_name
    return Path("results") / f"{int(config['time_s'])}s" / folder


def build_q_map(config: dict) -> np.ndarray:
    axis, _ = build_axis(config)
    grid_x, grid_y, grid_z = np.meshgrid(axis, axis, axis, indexing="ij")

    source_x = float(config["source_x"])
    source_y = float(config["source_y"])
    z_min = float(config["source_z_min"])
    z_max = float(config["source_z_max"])
    sigma_x = float(config["q_sigma_x"])
    sigma_y = float(config["q_sigma_y"])
    sigma_z = float(config["q_sigma_z"])

    z_distance_to_segment = np.maximum(z_min - grid_z, 0.0) + np.maximum(grid_z - z_max, 0.0)
    exponent = (
        ((grid_x - source_x) / sigma_x) ** 2
        + ((grid_y - source_y) / sigma_y) ** 2
        + (z_distance_to_segment / sigma_z) ** 2
    )
    return gaussian_q_peak(config) * np.exp(-0.5 * exponent)


def discrete_power_metrics(q_map: np.ndarray, config: dict, spacing_cm: float) -> dict[str, float]:
    target = absorbed_power_w(config)
    q_integral = float(np.sum(q_map) * spacing_cm ** 3)
    discrete_absorbed_power = float(float(config["C"]) * q_integral)
    return {
        "absorbed_power_target_w": float(target),
        "absorbed_power_discrete_w": discrete_absorbed_power,
        "absorbed_power_discrete_ratio": float(discrete_absorbed_power / (target + 1e-12)),
    }


def perfusion_factor(u: np.ndarray, config: dict) -> np.ndarray:
    if not bool(config.get("perfusion_shutoff", False)):
        return np.ones_like(u, dtype=np.float64)
    threshold_delta = float(config["perfusion_shutoff_temp_c"]) - float(config["tb_celsius"])
    smoothing = float(config.get("perfusion_shutoff_smoothing_c", 0.0))
    if smoothing <= 0.0:
        return (u < threshold_delta).astype(np.float64)
    z = np.clip((threshold_delta - u) / smoothing, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-z))


def cfl_info(config: dict) -> dict[str, float | bool]:
    _, h = build_axis(config)
    alpha = float(config["alpha"])
    cfl = alpha * float(config["dt"]) / (h ** 2)
    return {
        "h_cm": h,
        "alpha_dt_over_h2": cfl,
        "stable_explicit_3d": bool(cfl <= (1.0 / 6.0)),
    }


def _nearest_index(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(axis - float(value))))


def _curves_from_field(u: np.ndarray, axis: np.ndarray, config: dict) -> dict[str, float]:
    source_x = float(config["source_x"])
    source_y = float(config["source_y"])
    source_z = float(config["source_z"])
    source_x_index = _nearest_index(axis, source_x)
    source_y_index = _nearest_index(axis, source_y)
    source_z_index = _nearest_index(axis, source_z)
    left_x_index = _nearest_index(axis, source_x - 1.5)
    right_x_index = _nearest_index(axis, source_x + 1.5)
    return {
        "center": float(u[source_x_index, source_y_index, source_z_index]),
        "left_1p5cm": float(u[left_x_index, source_y_index, source_z_index]),
        "right_1p5cm": float(u[right_x_index, source_y_index, source_z_index]),
    }


def run_fdm_reference(config: dict) -> tuple[dict[str, Any], dict[str, Any]]:
    from core.sampling import build_grid

    axis, spacing_cm = build_axis(config)
    grid_size = int(config["grid_size"])
    dt = float(config["dt"])
    n_steps = int(config["n_time_steps"])
    alpha = float(config["alpha"])
    beta = float(config["beta"])

    q_map = build_q_map(config)
    u = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)
    curves = {"time": np.arange(n_steps + 1, dtype=np.float64) * dt, "center": [], "left_1p5cm": [], "right_1p5cm": []}
    u_min_all = 0.0
    u_max_all = 0.0

    initial = _curves_from_field(u, axis, config)
    for key in ["center", "left_1p5cm", "right_1p5cm"]:
        curves[key].append(initial[key])

    for step in range(n_steps):
        laplacian = np.zeros_like(u)
        laplacian[1:-1, 1:-1, 1:-1] = (
            u[2:, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1]
            + u[1:-1, 2:, 1:-1] + u[1:-1, :-2, 1:-1]
            + u[1:-1, 1:-1, 2:] + u[1:-1, 1:-1, :-2]
            - 6.0 * u[1:-1, 1:-1, 1:-1]
        ) / (spacing_cm ** 2)

        perfusion = beta * perfusion_factor(u, config) * u
        u_next = u + dt * (alpha * laplacian - perfusion + q_map)
        u_next[0, :, :] = 0.0
        u_next[-1, :, :] = 0.0
        u_next[:, 0, :] = 0.0
        u_next[:, -1, :] = 0.0
        u_next[:, :, 0] = 0.0
        u_next[:, :, -1] = 0.0
        u = u_next
        u_min_all = min(u_min_all, float(np.min(u)))
        u_max_all = max(u_max_all, float(np.max(u)))

        curve_values = _curves_from_field(u, axis, config)
        for key in ["center", "left_1p5cm", "right_1p5cm"]:
            curves[key].append(curve_values[key])

    grid = build_grid(config)
    extra = {
        "method": "explicit_fd_3d",
        "u_min_all_times": float(u_min_all),
        "u_max_all_times": float(u_max_all),
    }
    extra.update(cfl_info(config))
    extra.update(discrete_power_metrics(q_map, config, spacing_cm))
    metrics = common_3d_metrics(u.reshape(-1), grid, config, "FDM", extra=extra)
    outputs = {
        "u_final": u,
        "q_map": q_map,
        "curves": {key: np.asarray(value, dtype=np.float64) for key, value in curves.items()},
    }
    return outputs, metrics


def fdm_summary(metrics: dict[str, Any], config: dict) -> str:
    time_s = int(config["time_s"])
    lines = [
        "Model: FDM",
        f"Problem: {config['problem']}",
        f"Time: {time_s} s",
        f"Grid size: {metrics['grid_size']}",
        f"h: {metrics['h_cm']} cm",
        f"dt: {metrics['dt_s']} s",
        f"alpha: {metrics['alpha_cm2_per_s']} cm^2/s",
        f"alpha*dt/h^2: {metrics['alpha_dt_over_h2']}",
        f"stable_explicit_3d: {metrics['stable_explicit_3d']}",
        f"q_peak: {metrics['q_peak_degC_per_s']} degC/s",
        f"source_kernel_volume: {metrics['source_kernel_volume_cm3']} cm^3",
        f"u_max_all_times: {metrics['u_max_all_times']}",
        f"peak_temperature_{time_s}s: {metrics[f'peak_temperature_{time_s}s']}",
        f"center_temperature_{time_s}s: {metrics[f'center_temperature_{time_s}s']}",
        f"left_1p5cm_temperature_{time_s}s: {metrics[f'left_1p5cm_temperature_{time_s}s']}",
        f"right_1p5cm_temperature_{time_s}s: {metrics[f'right_1p5cm_temperature_{time_s}s']}",
        f"volume_50C_cm3_{time_s}s: {metrics[f'volume_50C_cm3_{time_s}s']}",
        f"volume_60C_cm3_{time_s}s: {metrics[f'volume_60C_cm3_{time_s}s']}",
    ]
    return "\n".join(lines) + "\n"


def run_fdm_experiment(config: dict, model_name: str = "FDM") -> dict[str, Any]:
    from core.sampling import build_grid
    from core.util import ensure_dir, save_json, save_text
    from eval.plot import save_q_volume_slices, save_volume_slices

    grid = build_grid(config)
    info = cfl_info(config)
    print(
        "FDM CFL | "
        f"h={info['h_cm']:.6g} cm | dt={float(config['dt']):.6g} s | "
        f"alpha={float(config['alpha']):.6g} cm^2/s | "
        f"alpha*dt/h^2={info['alpha_dt_over_h2']:.6g} | "
        f"stable if <=1/6: {info['stable_explicit_3d']}"
    )
    if not bool(info["stable_explicit_3d"]):
        warnings.warn("Explicit 3D FD stability condition failed: alpha*dt/h^2 > 1/6")
    print(
        "FDM source | "
        f"absorbed_power={absorbed_power_w(config):.6g} W | "
        f"source_volume={gaussian_source_volume_cm3(config):.6g} cm^3 | "
        f"q_peak={gaussian_q_peak(config):.6g} degC/s"
    )

    outputs, metrics = run_fdm_reference(config)
    out_dir = ensure_dir(output_dir(config, model_name))
    np.save(out_dir / "u_final.npy", outputs["u_final"].reshape(-1).astype(np.float32))
    np.savez(out_dir / "curves.npz", **outputs["curves"])
    save_json(metrics, out_dir / "metrics.json")
    save_json(config, out_dir / "config.json")
    save_text(fdm_summary(metrics, config), out_dir / "summary.txt")
    if bool(config.get("make_plots", True)):
        save_volume_slices(outputs["u_final"], grid, config, out_dir, prefix="slices")
        save_q_volume_slices(outputs["q_map"], grid, config, out_dir / "q_map_slices.png")
    print(f"FDM results saved to {out_dir}")
    return metrics
