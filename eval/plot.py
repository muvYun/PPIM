from __future__ import annotations

from pathlib import Path
import numpy as np

from core.util import ensure_dir


def _nearest_index(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(axis - float(value))))


def _source_points(config: dict) -> dict[str, float]:
    return {
        "x": float(config["source_x"]),
        "y": float(config["source_y"]),
        "z": float(config["source_z"]),
        "z_min": float(config["source_z_min"]),
        "z_max": float(config["source_z_max"]),
    }


def _annotate_antenna_x_margin_temperatures(ax, field: np.ndarray, axis: np.ndarray, config: dict, plane: str) -> None:
    source = _source_points(config)
    baseline_temperature_c = float(config["tb_celsius"])
    iy = _nearest_index(axis, source["y"])
    iz = _nearest_index(axis, source["z"])
    points = [
        ("-1.5 cm", source["x"] - 1.5, "#1565C0"),
        ("+1.5 cm", source["x"] + 1.5, "#2E7D32"),
    ]
    for label, x_cm, color in points:
        ix = _nearest_index(axis, x_cm)
        temperature = baseline_temperature_c + float(field[ix, iy, iz])
        if plane == "xy":
            plot_x, plot_y = axis[ix], axis[iy]
            offset = (4, 4)
        elif plane == "xz":
            plot_x, plot_y = axis[ix], axis[iz]
            offset = (4, 4)
        else:
            continue
        ax.scatter([plot_x], [plot_y], marker="o", c=color, s=20, edgecolors="white", linewidths=0.5, zorder=4)
        ax.annotate(
            f"{label}\nT={temperature:.1f}C",
            xy=(plot_x, plot_y),
            xytext=offset,
            textcoords="offset points",
            fontsize=6,
            color=color,
            zorder=5,
        )


def _draw_z_axis_source_overlays(axes, config: dict) -> None:
    source = _source_points(config)
    axes[0].scatter(
        [source["x"]],
        [source["y"]],
        marker="x",
        c="#4B0000",
        s=45,
        label="active radiating segment",
    )
    axes[1].plot(
        [source["x"], source["x"]],
        [source["z_min"], source["z_max"]],
        color="#4B0000",
        linewidth=2.0,
        label="active radiating segment",
    )
    axes[2].plot(
        [source["y"], source["y"]],
        [source["z_min"], source["z_max"]],
        color="#4B0000",
        linewidth=2.0,
        label="active radiating segment",
    )


def save_volume_slices(u_final: np.ndarray, grid: dict, config: dict, out_dir: str | Path, prefix: str) -> Path:
    import matplotlib.pyplot as plt

    out_dir = ensure_dir(out_dir)
    axis = grid["axis"]
    grid_size = len(axis)
    field = u_final.reshape((grid_size, grid_size, grid_size))

    ix = _nearest_index(axis, float(config["source_x"]))
    iy = _nearest_index(axis, float(config["source_y"]))
    iz = _nearest_index(axis, float(config["source_z"]))

    slices = [
        (field[:, :, iz].T, "x (cm)", "y (cm)", f"x-y at z={axis[iz]:.2f} cm"),
        (field[:, iy, :].T, "x (cm)", "z (cm)", f"x-z at y={axis[iy]:.2f} cm"),
        (field[ix, :, :].T, "y (cm)", "z (cm)", f"y-z at x={axis[ix]:.2f} cm"),
    ]

    slice_values = np.asarray([slice_data[0] for slice_data in slices])
    vmax = max(float(np.nanmax(slice_values)), 1e-6)
    vmin = min(0.0, float(np.nanmin(slice_values)))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    image = None
    for ax, (slice_arr, xlabel, ylabel, title) in zip(axes, slices):
        image = ax.imshow(
            slice_arr,
            origin="lower",
            extent=[axis[0], axis[-1], axis[0], axis[-1]],
            cmap="Reds",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    _draw_z_axis_source_overlays(axes, config)
    _annotate_antenna_x_margin_temperatures(axes[0], field, axis, config, "xy")
    _annotate_antenna_x_margin_temperatures(axes[1], field, axis, config, "xz")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[1].legend(fontsize=7, loc="upper right")
    axes[2].legend(fontsize=7, loc="upper right")

    fig.suptitle(f"Pennes bioheat simulation at t={int(config['time_s'])}s", fontsize=14)
    colorbar = fig.colorbar(image, ax=axes.tolist(), shrink=0.9, fraction=0.025, pad=0.015)
    colorbar.set_label("u = T - 37 (degC)")
    path = out_dir / f"{prefix}_{int(config['time_s'])}s.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_q_volume_slices(q_map: np.ndarray, grid: dict, config: dict, out_path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    axis = grid["axis"]
    grid_size = len(axis)
    q = q_map.reshape((grid_size, grid_size, grid_size))

    ix = _nearest_index(axis, float(config["source_x"]))
    iy = _nearest_index(axis, float(config["source_y"]))
    iz = _nearest_index(axis, float(config["source_z"]))

    slices = [
        (q[:, :, iz].T, "x (cm)", "y (cm)", f"q x-y at z={axis[iz]:.2f} cm"),
        (q[:, iy, :].T, "x (cm)", "z (cm)", f"q x-z at y={axis[iy]:.2f} cm"),
        (q[ix, :, :].T, "y (cm)", "z (cm)", f"q y-z at x={axis[ix]:.2f} cm"),
    ]

    vmax = max(float(np.nanmax(q)), 1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    image = None
    for ax, (slice_arr, xlabel, ylabel, title) in zip(axes, slices):
        image = ax.imshow(
            slice_arr,
            origin="lower",
            extent=[axis[0], axis[-1], axis[0], axis[-1]],
            cmap="Reds",
            vmin=0.0,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    _draw_z_axis_source_overlays(axes, config)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[1].legend(fontsize=7, loc="upper right")
    axes[2].legend(fontsize=7, loc="upper right")

    colorbar = fig.colorbar(image, ax=axes.tolist(), shrink=0.9, fraction=0.025, pad=0.015)
    colorbar.set_label("q (degC/s)")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
