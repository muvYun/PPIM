from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.metrics import nearest_index
from core.sampling import build_grid
from core.util import ensure_dir, sanitize_output_tag, save_json


REFERENCE_MODEL_NAME = "FDM"
NEURAL_MODEL_NAMES = ["PINN", "PINNMamba", "PPIM"]

PHYSICS_CONSISTENCY_KEYS = [
    "problem",
    "spatial_dim",
    "time_s",
    "grid_size",
    "dt",
    "domain_min",
    "domain_max",
    "domain_length",
    "space_scale_cm",
    "C",
    "k",
    "B",
    "alpha",
    "beta",
    "tb_celsius",
    "perfusion_shutoff",
    "perfusion_shutoff_temp_c",
    "perfusion_shutoff_smoothing_c",
    "source_type",
    "source_x",
    "source_y",
    "source_z",
    "source_z_min",
    "source_z_max",
    "power_w",
    "power_absorption_fraction",
    "q_sigma_x",
    "q_sigma_y",
    "q_sigma_z",
    "residual_time_scheme",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Compare all 3D neural models against the FDM reference")
    parser.add_argument("--time", type=int, required=True)
    parser.add_argument("--output_tag", type=str, default=None)
    return parser


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def model_folder_name(model_name: str, output_tag: str | None) -> str:
    return f"{model_name}_{output_tag}" if output_tag else model_name


def compare_output_name(output_tag: str | None) -> str:
    return f"compare_{output_tag}" if output_tag else "compare"


def values_match(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(float(left), float(right), rtol=1e-12, atol=1e-12))
    return left == right


def validate_config_consistency(configs: dict[str, dict[str, Any]], model_names: list[str]) -> None:
    mismatches: list[tuple[str, dict[str, Any]]] = []
    for key in PHYSICS_CONSISTENCY_KEYS:
        values_by_model = {name: config.get(key) for name, config in configs.items()}
        reference_value = values_by_model[REFERENCE_MODEL_NAME]
        if any(not values_match(reference_value, value) for value in values_by_model.values()):
            mismatches.append((key, values_by_model))

    if not mismatches:
        return

    rows = [
        "key | " + " | ".join(model_names),
        " | ".join(["---"] * (len(model_names) + 1)),
    ]
    for key, values_by_model in mismatches:
        rows.append(f"{key} | " + " | ".join(repr(values_by_model[name]) for name in model_names))
    raise ValueError("Comparison configs do not match:\n" + "\n".join(rows))


def monitor_indices(axis: np.ndarray, config: dict) -> tuple[int, int, int]:
    source_x = float(config["source_x"])
    source_y = float(config["source_y"])
    source_z = float(config["source_z"])
    source_x_index = nearest_index(axis, source_x)
    source_y_index = nearest_index(axis, source_y)
    source_z_index = nearest_index(axis, source_z)
    return source_x_index, source_y_index, source_z_index


def comparison_metrics(model_name: str, model_field: np.ndarray, reference_field: np.ndarray) -> dict[str, Any]:
    error = model_field - reference_field
    error_flat = error.reshape(-1)
    reference_flat = reference_field.reshape(-1)
    machine_epsilon = np.finfo(np.float64).eps
    reference_l1 = max(float(np.linalg.norm(reference_flat, ord=1)), machine_epsilon)
    reference_l2 = max(float(np.linalg.norm(reference_flat, ord=2)), machine_epsilon)

    return {
        f"{model_name}_abs_final": float(np.mean(np.abs(error_flat))),
        f"{model_name}_rel_L1_final": float(np.linalg.norm(error_flat, ord=1) / reference_l1),
        f"{model_name}_rel_L2_final": float(np.linalg.norm(error_flat, ord=2) / reference_l2),
    }


def compare_model_names() -> list[str]:
    return [REFERENCE_MODEL_NAME, *NEURAL_MODEL_NAMES]


def relative_change_metrics(metrics: dict[str, Any], baseline_model: str, proposed_model: str) -> dict[str, Any]:
    machine_epsilon = np.finfo(np.float64).eps
    out: dict[str, Any] = {}

    baseline_abs = float(metrics[f"{baseline_model}_abs_final"])
    proposed_abs = float(metrics[f"{proposed_model}_abs_final"])
    abs_delta = proposed_abs - baseline_abs
    abs_percent_change = 100.0 * abs_delta / max(abs(baseline_abs), machine_epsilon)
    abs_direction = "decrease" if abs_delta < 0.0 else "increase" if abs_delta > 0.0 else "same"
    abs_prefix = f"{baseline_model}_vs_{proposed_model}_abs"
    out[f"{abs_prefix}_delta"] = float(abs_delta)
    out[f"{abs_prefix}_delta_percent_change"] = float(abs_percent_change)
    out[f"{abs_prefix}_delta_direction"] = abs_direction

    for norm_name in ["L1", "L2"]:
        baseline_value = float(metrics[f"{baseline_model}_rel_{norm_name}_final"])
        proposed_value = float(metrics[f"{proposed_model}_rel_{norm_name}_final"])
        delta = proposed_value - baseline_value
        percent_change = 100.0 * delta / max(abs(baseline_value), machine_epsilon)
        direction = "decrease" if delta < 0.0 else "increase" if delta > 0.0 else "same"
        prefix = f"{baseline_model}_vs_{proposed_model}_rel_{norm_name}"
        out[f"{prefix}_delta"] = float(delta)
        out[f"{prefix}_percent_change"] = float(percent_change)
        out[f"{prefix}_direction"] = direction
    return out


def pairwise_change_metrics(metrics: dict[str, Any], neural_model_names: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for baseline_index, baseline_model in enumerate(neural_model_names[:-1]):
        for proposed_model in neural_model_names[baseline_index + 1:]:
            out.update(relative_change_metrics(metrics, baseline_model, proposed_model))
    return out


def slice_planes(source_x_index: int, source_y_index: int, source_z_index: int):
    return [
        ("x-y", lambda field: field[:, :, source_z_index].T, add_segment_xy),
        ("x-z", lambda field: field[:, source_y_index, :].T, add_segment_xz),
        ("y-z", lambda field: field[source_x_index, :, :].T, add_segment_yz),
    ]


def add_segment_xy(ax, config: dict) -> None:
    ax.scatter(
        [float(config["source_x"])],
        [float(config["source_y"])],
        marker="x",
        c="#4B0000",
        s=45,
        label="active radiating segment",
    )


def add_segment_xz(ax, config: dict) -> None:
    ax.plot(
        [float(config["source_x"]), float(config["source_x"])],
        [float(config["source_z_min"]), float(config["source_z_max"])],
        color="#4B0000",
        linewidth=2.0,
        label="active radiating segment",
    )


def add_segment_yz(ax, config: dict) -> None:
    ax.plot(
        [float(config["source_y"]), float(config["source_y"])],
        [float(config["source_z_min"]), float(config["source_z_max"])],
        color="#4B0000",
        linewidth=2.0,
        label="active radiating segment",
    )


def positive_vmax(arrays: list[np.ndarray]) -> float:
    vmax = max(float(np.nanmax(array)) for array in arrays)
    return max(vmax, 1e-12)


def symmetric_error_vmax(arrays: list[np.ndarray]) -> float:
    vmax = max(float(np.nanmax(np.abs(array))) for array in arrays)
    return max(vmax, 1e-12)


def error_maps(
    fields: dict[str, np.ndarray],
    model_names: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    reference_field = fields[REFERENCE_MODEL_NAME]
    reference_flat = reference_field.reshape(-1)
    machine_epsilon = np.finfo(np.float64).eps
    reference_l1 = max(float(np.linalg.norm(reference_flat, ord=1)), machine_epsilon)
    reference_l2_squared = max(float(np.sum(reference_flat**2)), machine_epsilon)

    signed_error_maps: dict[str, np.ndarray] = {}
    abs_error_maps: dict[str, np.ndarray] = {}
    rel_l1_maps: dict[str, np.ndarray] = {}
    rel_l2_maps: dict[str, np.ndarray] = {}
    for name in model_names:
        if name == REFERENCE_MODEL_NAME:
            continue
        error = fields[name] - reference_field
        signed_error_maps[f"{name}-FDM"] = error
        abs_error_maps[f"|{name}-FDM|"] = np.abs(error)
        rel_l1_maps[f"rel L1 FDM-{name}"] = np.abs(error) / reference_l1
        rel_l2_maps[f"rel L2 FDM-{name}"] = (error**2) / reference_l2_squared
    return signed_error_maps, abs_error_maps, rel_l1_maps, rel_l2_maps


def save_field_grid(
    fields_by_row: dict[str, np.ndarray],
    grid: dict,
    config: dict,
    out_path: Path,
    title: str,
    cmap: str,
    colorbar_label: str,
    *,
    vmin: float = 0.0,
    vmax: float | None = None,
) -> None:
    import matplotlib.pyplot as plt

    axis = grid["axis"].astype(np.float64)
    source_x_index, source_y_index, source_z_index = monitor_indices(axis, config)
    row_names = list(fields_by_row.keys())
    row_count = len(row_names)
    fig, axes = plt.subplots(row_count, 3, figsize=(15, 3.8 * row_count), constrained_layout=True)
    axes = np.atleast_2d(axes)
    extent = [axis[0], axis[-1], axis[0], axis[-1]]
    vmax = positive_vmax(list(fields_by_row.values())) if vmax is None else vmax
    planes = slice_planes(source_x_index, source_y_index, source_z_index)
    shared_image = None

    for row_index, (row_name, field) in enumerate(fields_by_row.items()):
        for column_index, (plane_name, slice_field, add_source_overlay) in enumerate(planes):
            axis_handle = axes[row_index, column_index]
            shared_image = axis_handle.imshow(
                slice_field(field),
                origin="lower",
                extent=extent,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            add_source_overlay(axis_handle, config)
            axis_handle.set_title(plane_name if row_index == 0 else "")
            axis_handle.set_xlabel("")
            axis_handle.set_ylabel(row_name if column_index == 0 else "")

    if shared_image is not None:
        colorbar = fig.colorbar(shared_image, ax=axes.ravel().tolist(), shrink=0.85, fraction=0.025, pad=0.015)
        colorbar.set_label(colorbar_label)

    fig.suptitle(title, fontsize=16)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_compare_figures(
    fields: dict[str, np.ndarray],
    grid: dict,
    config: dict,
    out_dir: Path,
    time_s: int,
    model_names: list[str],
) -> None:
    heat_vmax = positive_vmax([fields[name] for name in model_names])
    save_field_grid(
        {name: fields[name] for name in model_names},
        grid,
        config,
        out_dir / "heat_map.png",
        f"Pennes bioheat simulation heat maps at t={time_s}s",
        "Reds",
        "u = T - 37 (degC)",
        vmax=heat_vmax,
    )

    signed_error_maps, abs_error_maps, rel_l1_maps, rel_l2_maps = error_maps(fields, model_names)
    error_vmax = symmetric_error_vmax(list(signed_error_maps.values()))
    save_field_grid(
        signed_error_maps,
        grid,
        config,
        out_dir / "signed_error.png",
        f"Pennes bioheat simulation signed error maps at t={time_s}s",
        "coolwarm",
        "signed error: model - FDM (degC)",
        vmin=-error_vmax,
        vmax=error_vmax,
    )
    save_field_grid(
        abs_error_maps,
        grid,
        config,
        out_dir / "abs_error.png",
        f"Pennes bioheat simulation absolute error maps at t={time_s}s",
        "viridis",
        "absolute error (degC)",
    )
    save_field_grid(
        rel_l1_maps,
        grid,
        config,
        out_dir / "rel_L1_error.png",
        f"Pennes bioheat simulation relative L1 contribution maps at t={time_s}s",
        "viridis",
        "relative L1 contribution",
    )
    save_field_grid(
        rel_l2_maps,
        grid,
        config,
        out_dir / "rel_L2_error.png",
        f"Pennes bioheat simulation relative L2 contribution maps at t={time_s}s",
        "viridis",
        "relative L2 squared contribution",
    )


def main() -> None:
    args = build_parser().parse_args()
    output_tag = sanitize_output_tag(args.output_tag)
    base_dir = PROJECT_ROOT / "results" / f"{int(args.time)}s"
    model_names = compare_model_names()
    selected_neural_models = [name for name in model_names if name != REFERENCE_MODEL_NAME]
    model_dirs = {name: base_dir / model_folder_name(name, output_tag) for name in model_names}
    configs = {name: load_json(model_dirs[name] / "config.json") for name in model_names}
    validate_config_consistency(configs, model_names)
    reference_config = configs[REFERENCE_MODEL_NAME]
    grid = build_grid(reference_config)
    grid_size = int(reference_config["grid_size"])
    fields: dict[str, np.ndarray] = {}
    for name in model_names:
        model_dir = model_dirs[name]
        fields[name] = np.load(model_dir / "u_final.npy").reshape((grid_size, grid_size, grid_size))

    metrics: dict[str, Any] = {
        "time_s": int(args.time),
        "reference": REFERENCE_MODEL_NAME,
        "neural_models": selected_neural_models,
        "included_models": model_names,
        "output_tag": output_tag,
    }
    for name in selected_neural_models:
        metrics.update(comparison_metrics(name, fields[name], fields[REFERENCE_MODEL_NAME]))
    metrics.update(pairwise_change_metrics(metrics, selected_neural_models))

    out_dir = ensure_dir(base_dir / compare_output_name(output_tag))
    save_json(metrics, out_dir / "compare_metrics.json")
    save_compare_figures(
        fields,
        grid,
        reference_config,
        out_dir,
        int(args.time),
        model_names,
    )
    tag_text = f" output_tag={output_tag}" if output_tag else ""
    print(f"Comparison{tag_text} saved to {out_dir}")


if __name__ == "__main__":
    main()
