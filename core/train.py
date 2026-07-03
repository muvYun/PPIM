from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_config
from core.metrics import common_3d_metrics
from core.sampling import build_grid, sample_spatial_indices
from core.sequence import build_sliding_starts, build_coords_seq
from core.util import ensure_dir, get_device, get_n_params, init_weights, save_json, save_text, set_seed
from eval.plot import save_volume_slices
from physics.forcing import absorbed_power_w, gaussian_q_peak, gaussian_source_volume_cm3, q_forcing_at
from physics.pennes import continuous_pennes_residual_nd, pennes_residual


def output_dir(config: dict, model_name: str) -> Path:
    tag = config.get("output_tag")
    folder = f"{model_name}_{tag}" if tag else model_name
    return Path("results") / f"{int(config['time_s'])}s" / folder


def build_model(config: dict, device: torch.device, model_name: str) -> nn.Module:
    if model_name == "PINNMamba":
        from models.PINNMamba import Model as PINNMambaModel

        model = PINNMambaModel(in_dim=4, out_dim=1, profile=str(config.get("pinnmamba_profile", "BASE")).upper())
    elif model_name == "PPIM":
        from models.PPIM import Model as PPIMModel

        model = PPIMModel(
            in_dim=5,
            out_dim=1,
            profile=str(config.get("ppim_profile", "BASE")).upper(),
            config=config,
        )
    elif model_name == "PINN":
        from models.PINN import PINNModel

        model = PINNModel(
            in_dim=4,
            out_dim=1,
            width=int(config["pinn_width"]),
            depth=int(config["pinn_depth"]),
            activation=str(config["pinn_activation"]),
            fourier_features=int(config["pinn_fourier_features"]),
            fourier_sigma=float(config["pinn_fourier_sigma"]),
        )
    else:
        raise ValueError(f"Unsupported neural model={model_name}")
    model.to(device)
    model.apply(init_weights)
    if hasattr(model, "reset_pennes_initialization"):
        model.reset_pennes_initialization(config)
    return model


def _hard_icbc_transform(raw: torch.Tensor, coords_model: torch.Tensor, config: dict) -> torch.Tensor:
    u_delta_t = float(config["u_scale"]) * raw
    if not bool(config.get("hard_icbc", True)):
        return u_delta_t

    t_phys = coords_model[..., 3:4] * float(config["time_scale_s"])
    boundary_gate = coords_model.new_ones(coords_model[..., 0:1].shape)
    for dim in range(3):
        normalized_coord = coords_model[..., dim:dim + 1]
        boundary_gate = boundary_gate * normalized_coord * (1.0 - normalized_coord)
    boundary_gate = 64.0 * boundary_gate
    time_gate = 1.0 - torch.exp(-t_phys / float(config["hard_time_tau"]))
    return u_delta_t * boundary_gate * time_gate


def make_forward_u(model: nn.Module, config: dict):
    def forward_u(coords_model: torch.Tensor) -> torch.Tensor:
        spatial_coords = coords_model[..., :3]
        time_coords = coords_model[..., 3:4]
        if bool(getattr(model, "expects_q_condition", False)):
            source_term = q_forcing_at(coords_model, config)
            source_scale = float(config.get("ppim_q_norm_scale", 0.0))
            if source_scale <= 0.0:
                source_scale = gaussian_q_peak(config)
            normalization_eps = float(config.get("ppim_q_norm_eps", 1e-12))
            normalized_source = source_term / max(source_scale, normalization_eps)
            normalized_source = torch.clamp(normalized_source, min=0.0)
            raw_output = model(spatial_coords, time_coords, normalized_source)
        else:
            raw_output = model(spatial_coords, time_coords)
        return _hard_icbc_transform(raw_output, coords_model, config)
    return forward_u


def _tensor(array: np.ndarray, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(array, dtype=torch.float32, device=device, requires_grad=requires_grad)


def iter_training_start_chunks(all_starts: np.ndarray, config: dict):
    n_starts = len(all_starts)
    start_batch_size = min(max(1, int(config.get("start_batch_size", 2))), n_starts)
    for start in range(0, n_starts, start_batch_size):
        yield all_starts[start:start + start_batch_size]


def iter_overlap_start_chunks(all_starts: np.ndarray, config: dict):
    n_starts = len(all_starts)
    if n_starts < 2:
        return
    start_batch_size = min(max(2, int(config.get("start_batch_size", 2))), n_starts)
    start = 0
    while start < n_starts - 1:
        stop = min(start + start_batch_size, n_starts)
        yield all_starts[start:stop]
        start = stop - 1


def compute_residual_losses(
    model: nn.Module,
    grid: dict,
    config: dict,
    device: torch.device,
    spatial_indices: np.ndarray,
    starts: np.ndarray,
    model_name: str,
) -> dict[str, torch.Tensor]:
    coords_np = build_coords_seq(grid["points"][spatial_indices], starts, config)
    forward_u = make_forward_u(model, config)

    if model_name == "PINN":
        residual_type = str(config.get("pinn_residual", "discrete_explicit")).lower()
        if residual_type in {"discrete_explicit", "explicit", "discrete"}:
            coords = _tensor(coords_np, device, requires_grad=False)
            u = forward_u(coords)
            terms = pennes_residual(forward_u, coords, u, config)
        elif residual_type == "continuous_nd":
            coords = _tensor(coords_np, device, requires_grad=True)
            terms = continuous_pennes_residual_nd(forward_u, coords, config)
            u = terms["u"]
        else:
            raise ValueError(f"Unsupported PINN residual={residual_type!r}")
    else:
        coords = _tensor(coords_np, device, requires_grad=False)
        u = forward_u(coords)
        terms = pennes_residual(forward_u, coords, u, config)

    return {
        "res": torch.mean(terms["residual"] ** 2),
        "nonneg": torch.mean(torch.relu(-u) ** 2),
        "u_min": u.detach().min(),
        "u_max": u.detach().max(),
    }


def compute_sequence_loss(
    model: nn.Module,
    grid: dict,
    config: dict,
    device: torch.device,
    spatial_indices: np.ndarray,
    starts: np.ndarray,
) -> torch.Tensor:
    if len(starts) < 2:
        return torch.tensor(0.0, dtype=torch.float32, device=device)

    n_spatial = len(spatial_indices)
    n_starts = len(starts)
    sequence_length = int(config["num_step"])
    coords_np = build_coords_seq(grid["points"][spatial_indices], starts, config)
    coords = _tensor(coords_np, device, requires_grad=False)
    forward_u = make_forward_u(model, config)
    u = forward_u(coords)
    u_grid = u.reshape(n_spatial, n_starts, sequence_length, 1)
    return torch.mean((u_grid[:, :-1, 1:, :] - u_grid[:, 1:, :-1, :]) ** 2)


def train_sequence_sweep_iteration(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    grid: dict,
    config: dict,
    device: torch.device,
    spatial_indices: np.ndarray,
    all_sequence_starts: np.ndarray,
    model_name: str,
) -> dict[str, float]:
    lambda_res = float(config["lambda_res"])
    lambda_seq = float(config["lambda_seq"])
    lambda_nonneg = float(config.get("lambda_nonneg", 0.0))
    n_starts = max(1, len(all_sequence_starts))
    n_overlap_pairs = max(0, len(all_sequence_starts) - 1)

    optimizer.zero_grad(set_to_none=True)
    res_avg = 0.0
    seq_avg = 0.0
    nonneg_avg = 0.0
    u_min = float("inf")
    u_max = float("-inf")

    for starts in iter_training_start_chunks(all_sequence_starts, config):
        weight = float(len(starts)) / float(n_starts)
        losses = compute_residual_losses(model, grid, config, device, spatial_indices, starts, model_name)
        loss = lambda_res * losses["res"] + lambda_nonneg * losses["nonneg"]
        if lambda_res != 0.0 or lambda_nonneg != 0.0:
            (weight * loss).backward()
        res_avg += weight * float(losses["res"].detach().cpu().item())
        nonneg_avg += weight * float(losses["nonneg"].detach().cpu().item())
        u_min = min(u_min, float(losses["u_min"].detach().cpu().item()))
        u_max = max(u_max, float(losses["u_max"].detach().cpu().item()))

    if lambda_seq != 0.0 and n_overlap_pairs > 0:
        for starts in iter_overlap_start_chunks(all_sequence_starts, config):
            pair_count = max(0, len(starts) - 1)
            if pair_count == 0:
                continue
            weight = float(pair_count) / float(n_overlap_pairs)
            seq_loss = compute_sequence_loss(model, grid, config, device, spatial_indices, starts)
            (lambda_seq * weight * seq_loss).backward()
            seq_avg += weight * float(seq_loss.detach().cpu().item())

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config["grad_clip_norm"]))
    optimizer.step()
    total = lambda_res * res_avg + lambda_seq * seq_avg + lambda_nonneg * nonneg_avg
    return {
        "total": total,
        "res": res_avg,
        "seq": seq_avg,
        "nonneg": nonneg_avg,
        "u_min": u_min,
        "u_max": u_max,
    }


@torch.no_grad()
def predict_time_slice_from_windows(model: nn.Module, points: np.ndarray, target_time: float, config: dict, device: torch.device) -> np.ndarray:
    model.eval()
    forward_u = make_forward_u(model, config)
    all_sequence_starts = build_sliding_starts(config)
    sequence_length = int(config["num_step"])
    valid_starts = np.asarray(
        [start for start in all_sequence_starts if float(start) <= target_time <= float(start + sequence_length - 1)],
        dtype=np.int64,
    )
    if valid_starts.size == 0:
        raise ValueError(f"No valid sequence windows cover target_time={target_time}")

    sums = np.zeros((points.shape[0],), dtype=np.float64)
    point_batch_size = int(config["eval_batch_spatial"])
    start_chunk = max(1, int(config.get("eval_batch_starts", len(valid_starts))))
    for point_start in range(0, points.shape[0], point_batch_size):
        point_batch = points[point_start:point_start + point_batch_size]
        batch_sum = np.zeros((point_batch.shape[0],), dtype=np.float64)
        batch_count = 0
        for start0 in range(0, valid_starts.shape[0], start_chunk):
            starts_chunk = valid_starts[start0:start0 + start_chunk]
            coords_np = build_coords_seq(point_batch, starts_chunk, config)
            coords = _tensor(coords_np, device)
            u = forward_u(coords).detach().cpu().numpy().reshape(
                point_batch.shape[0],
                starts_chunk.shape[0],
                sequence_length,
            )
            for start_idx, start_time in enumerate(starts_chunk):
                token_idx = int(round(target_time - float(start_time)))
                batch_sum += u[:, start_idx, token_idx]
                batch_count += 1
        sums[point_start:point_start + point_batch.shape[0]] = batch_sum / max(1, batch_count)
    return sums.astype(np.float32)


@torch.no_grad()
def predict_points_time(model: nn.Module, points: np.ndarray, config: dict, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    forward_u = make_forward_u(model, config)
    all_sequence_starts = build_sliding_starts(config)
    time_s = int(config["time_s"])
    sequence_length = int(config["num_step"])
    sums = np.zeros((points.shape[0], time_s + 1), dtype=np.float64)
    counts = np.zeros((time_s + 1,), dtype=np.float64)
    start_chunk = max(1, int(config.get("eval_batch_starts", len(all_sequence_starts))))
    for start0 in range(0, all_sequence_starts.shape[0], start_chunk):
        starts_chunk = all_sequence_starts[start0:start0 + start_chunk]
        coords_np = build_coords_seq(points, starts_chunk, config)
        coords = _tensor(coords_np, device)
        u = forward_u(coords).detach().cpu().numpy().reshape(points.shape[0], starts_chunk.shape[0], sequence_length)
        for start_idx, start_time in enumerate(starts_chunk):
            for step_idx in range(sequence_length):
                time_idx = int(start_time + step_idx)
                sums[:, time_idx] += u[:, start_idx, step_idx]
                counts[time_idx] += 1.0
    counts[counts == 0] = 1.0
    return (sums / counts[None, :]).astype(np.float32), np.arange(time_s + 1, dtype=np.float32)


def compute_metrics(
    model: nn.Module,
    grid: dict,
    config: dict,
    device: torch.device,
    final_losses: dict[str, float],
    output_directory: Path,
    model_name: str,
) -> dict[str, Any]:
    points = grid["points"]
    time_s = int(config["time_s"])
    u_final = predict_time_slice_from_windows(model, points, float(time_s), config, device)
    np.save(output_directory / "u_final.npy", u_final.astype(np.float32))

    curve_points = np.asarray(
        [
            [float(config["source_x"]), float(config["source_y"]), float(config["source_z"])],
            [float(config["source_x"]) - 1.5, float(config["source_y"]), float(config["source_z"])],
            [float(config["source_x"]) + 1.5, float(config["source_y"]), float(config["source_z"])],
        ],
        dtype=np.float32,
    )
    curves, curve_times = predict_points_time(model, curve_points, config, device)
    np.savez(
        output_directory / "curves.npz",
        time=curve_times,
        center=curves[0],
        left_1p5cm=curves[1],
        right_1p5cm=curves[2],
    )

    all_sequence_starts = build_sliding_starts(config)
    start_batch_size = min(max(1, int(config.get("start_batch_size", 1))), max(1, all_sequence_starts.shape[0]))
    overlap_batch_size = min(max(2, int(config.get("start_batch_size", 2))), max(2, all_sequence_starts.shape[0]))
    extra = {
        "sequence_length": int(config["num_step"]),
        "num_sequences": int(all_sequence_starts.shape[0]),
        "train_start_batch_size": int(config.get("start_batch_size", 0)),
        "train_chunks_per_iter": int(np.ceil(all_sequence_starts.shape[0] / start_batch_size)),
        "train_overlap_chunks_per_iter": int(
            np.ceil(max(0, all_sequence_starts.shape[0] - 1) / max(1, overlap_batch_size - 1))
        ),
        "residual_time_scheme": str(config.get("residual_time_scheme", "explicit")),
        "lambda_seq": float(config.get("lambda_seq", 0.0)),
        "final_total": final_losses.get("total", float("nan")),
        "final_res": final_losses.get("res", float("nan")),
        "final_seq": final_losses.get("seq", float("nan")),
        "final_nonneg": final_losses.get("nonneg", float("nan")),
        "final_u_min": final_losses.get("u_min", float("nan")),
        "final_u_max": final_losses.get("u_max", float("nan")),
    }
    if model_name == "PINN":
        extra.update(
            {
                "pinn_residual": str(config.get("pinn_residual", "discrete_explicit")),
                "pinn_width": int(config["pinn_width"]),
                "pinn_depth": int(config["pinn_depth"]),
                "pinn_activation": str(config["pinn_activation"]),
                "pinn_fourier_features": int(config["pinn_fourier_features"]),
                "pinn_fourier_sigma": float(config["pinn_fourier_sigma"]),
                "pinn_temperature_scale_c": float(config["pinn_temperature_scale_c"]),
            }
        )
    if model_name == "PINNMamba":
        extra.update(
            {
                "pinnmamba_profile": str(config.get("pinnmamba_profile", "BASE")),
            }
        )
    if model_name == "PPIM":
        extra.update(
            {
                "ppim_profile": str(config.get("ppim_profile", "BASE")),
                "ppim_q_conditioned": bool(config.get("ppim_q_conditioned", True)),
                "ppim_pennes_decay_init": bool(config.get("ppim_pennes_decay_init", True)),
                "ppim_dt_init_s": float(config.get("ppim_dt_init_s", config.get("dt", 1.0))),
                "ppim_q_norm_scale": float(config.get("ppim_q_norm_scale", 0.0)),
                "ppim_q_norm_eps": float(config.get("ppim_q_norm_eps", 1e-12)),
            }
        )
    metrics = common_3d_metrics(u_final, grid, config, model_name, extra=extra)
    if bool(config.get("make_plots", True)):
        save_volume_slices(u_final, grid, config, output_directory, prefix="slices")
    return metrics


def run_experiment(model_name: str, config: dict | None = None, time_s: int | None = None) -> dict[str, Any]:
    if config is None:
        if time_s is None:
            raise ValueError("run_experiment requires config or time_s")
        config = get_config(time_s=time_s)
    config["model_name"] = model_name
    if model_name == "PINN":
        config["lambda_seq"] = 0.0

    set_seed(int(config["seed"]))
    device = get_device()
    grid = build_grid(config)
    random_generator = np.random.default_rng(int(config["seed"]))
    all_sequence_starts = build_sliding_starts(config)

    model = build_model(config, device, model_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    output_directory = ensure_dir(output_dir(config, model_name))

    run_label = model_name
    tqdm.write(f"[{run_label}] device={device}")
    tqdm.write(f"[{run_label}] n_params={get_n_params(model)}")
    tqdm.write(
        f"[{run_label}] domain=[0,10]^3 cm | grid={int(config['grid_size'])} | "
        f"dt={float(config['dt']):.6g}s | t=0..{int(config['time_s'])}s"
    )
    tqdm.write(
        f"[{run_label}] sequence_length={int(config['num_step'])} | "
        f"total_sequences={len(all_sequence_starts)} | train_start_batch_size={int(config['start_batch_size'])}"
    )
    tqdm.write(f"[{run_label}] PDE: u_t - alpha*(u_xx+u_yy+u_zz) + beta_eff*u - q = 0")
    tqdm.write(
        f"[{run_label}] alpha={config['alpha']:.6g} cm^2/s | beta={config['beta']:.6g} 1/s | "
        f"absorbed={absorbed_power_w(config):.6g} W | volume={gaussian_source_volume_cm3(config):.6g} cm^3 | "
        f"q_peak={gaussian_q_peak(config):.6g} degC/s"
    )

    latest_losses: dict[str, float] = {
        "total": float("nan"),
        "res": float("nan"),
        "seq": float("nan"),
        "nonneg": float("nan"),
        "u_min": float("nan"),
        "u_max": float("nan"),
    }
    progress = tqdm(range(int(config["num_iters"])), desc=f"[{run_label}]", dynamic_ncols=True)
    for iteration in progress:
        spatial_indices = sample_spatial_indices(grid, config, random_generator)
        losses = train_sequence_sweep_iteration(
            model,
            optimizer,
            grid,
            config,
            device,
            spatial_indices,
            all_sequence_starts,
            model_name,
        )
        for key in latest_losses:
            latest_losses[key] = float(losses[key])
        if iteration % int(config["print_every"]) == 0:
            tqdm.write(
                f"[{run_label}] iter={iteration:04d} | total={latest_losses['total']:.6f} | "
                f"res={latest_losses['res']:.6f} | seq={latest_losses['seq']:.6f} | "
                f"u=[{latest_losses['u_min']:.4f},{latest_losses['u_max']:.4f}]"
            )

    metrics = compute_metrics(model, grid, config, device, latest_losses, output_directory, model_name)
    save_json(metrics, output_directory / "metrics.json")
    save_json(config, output_directory / "config.json")
    save_text(_summary(metrics, config), output_directory / "summary.txt")
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config, "metrics": metrics},
        output_directory / "checkpoint.pt",
    )
    tqdm.write(f"[{run_label}] saved to {output_directory}")
    return metrics


def _summary(metrics: dict[str, Any], config: dict) -> str:
    time_s = int(config["time_s"])
    lines = [
        f"Model: {metrics['model']}",
        f"Problem: {metrics['problem']}",
        f"Time: {metrics['time_s']} s",
        f"Grid size: {metrics['grid_size']}",
        f"Sequence length: {metrics.get('sequence_length')}",
        f"Num sequences: {metrics.get('num_sequences')}",
        f"residual_time_scheme: {metrics.get('residual_time_scheme')}",
        f"lambda_seq: {metrics.get('lambda_seq')}",
        f"Equation: {metrics['equation']}",
        f"alpha: {metrics['alpha_cm2_per_s']}",
        f"beta: {metrics['beta_per_s']}",
        f"perfusion_shutoff: {metrics['perfusion_shutoff']}",
        f"perfusion_shutoff_smoothing_c: {metrics['perfusion_shutoff_smoothing_c']}",
        f"source_kernel_volume: {metrics['source_kernel_volume_cm3']} cm^3",
        f"q_peak: {metrics['q_peak_degC_per_s']} degC/s",
    ]
    if metrics["model"] == "PINN":
        lines.extend(
            [
                f"PINN residual: {metrics.get('pinn_residual')}",
                f"PINN activation: {metrics.get('pinn_activation')}",
                f"PINN width: {metrics.get('pinn_width')}",
                f"PINN depth: {metrics.get('pinn_depth')}",
                f"PINN fourier_features: {metrics.get('pinn_fourier_features')}",
                f"PINN fourier_sigma: {metrics.get('pinn_fourier_sigma')}",
                f"PINN temperature_scale_c: {metrics.get('pinn_temperature_scale_c')}",
            ]
        )
    if metrics["model"] == "PINNMamba":
        lines.extend(
            [
                f"PINNMamba profile: {metrics.get('pinnmamba_profile')}",
                f"PINNMamba lambda_seq: {metrics.get('lambda_seq')}",
            ]
        )
    if metrics["model"] == "PPIM":
        lines.extend(
            [
                f"PPIM profile: {metrics.get('ppim_profile')}",
                f"PPIM q-conditioned input: {metrics.get('ppim_q_conditioned')}",
                f"PPIM Pennes-aware decay initialization: {metrics.get('ppim_pennes_decay_init')}",
                f"PPIM dt_init_s: {metrics.get('ppim_dt_init_s')}",
                f"PPIM lambda_seq: {metrics.get('lambda_seq')}",
            ]
        )
    lines.extend(
        [
            "",
            f"final_total: {metrics.get('final_total')}",
            f"final_res: {metrics.get('final_res')}",
            f"final_seq: {metrics.get('final_seq')}",
            f"peak_temperature_{time_s}s: {metrics.get(f'peak_temperature_{time_s}s')}",
            f"center_temperature_{time_s}s: {metrics.get(f'center_temperature_{time_s}s')}",
            f"left_1p5cm_temperature_{time_s}s: {metrics.get(f'left_1p5cm_temperature_{time_s}s')}",
            f"right_1p5cm_temperature_{time_s}s: {metrics.get(f'right_1p5cm_temperature_{time_s}s')}",
            f"volume_50C_cm3_{time_s}s: {metrics.get(f'volume_50C_cm3_{time_s}s')}",
            f"volume_60C_cm3_{time_s}s: {metrics.get(f'volume_60C_cm3_{time_s}s')}",
        ]
    )
    return "\n".join(lines) + "\n"
