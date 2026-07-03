from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

PROBLEM = "3D_pennes"


def _base_config() -> dict[str, Any]:
    config: dict[str, Any] = {
        # reproducibility / runtime
        "seed": 42,
        "model_name": "PPIM",

        # fixed 3D liver-only domain
        "problem": PROBLEM,
        "spatial_dim": 3,
        "domain_min": 0.0,
        "domain_max": 10.0,
        "domain_length": 10.0,
        "space_scale_cm": 10.0,
        "grid_size": 101,

        # fixed time step
        "t_min": 0.0,
        "dt": 1.0,
        "n_time_steps": 0,
        "num_step": 7,
        "start_min": 0,
        "start_max": 0,
        "sequence_length": 7,
        "start_batch_size": 16,

        # liver-only Pennes coefficients divided by volumetric heat capacity C
        # PDE: u_t - alpha * (u_xx + u_yy + u_zz) + beta_eff * u - q = 0
        "C": 3.685,          # J/(cm^3*C)
        "k": 0.0055,         # W/(cm*C)
        "B": 0.05,           # W/(cm^3*C)
        "alpha": 0.0055 / 3.685,  # cm^2/s
        "beta": 0.05 / 3.685,     # 1/s
        "tb_celsius": 37.0,
        "perfusion_shutoff": True,
        "perfusion_shutoff_temp_c": 60.0,
        "perfusion_shutoff_smoothing_c": 2.0,
        "residual_time_scheme": "explicit",

        # SAR-like Gaussian surrogate source around a 1.5 cm active radiating segment along z.
        "source_type": "gaussian",
        "source_x": 5.0,
        "source_y": 5.0,
        "source_z_min": 4.25,
        "source_z_max": 5.75,
        "source_z": 5.0,
        "power_w": 65.0,
        "power_absorption_fraction": 0.64,
        "q_sigma_x": 1.20,
        "q_sigma_y": 1.20,
        "q_sigma_z": 1.10,
        "source_always_in_batch": True,
        "source_ratio": 0.25,

        # model output and constraints
        "u_scale": 100.0,
        "hard_icbc": True,
        "hard_time_tau": 1.0,

        # training
        "optimizer": "Adam",
        "num_iters": 3000,
        "print_every": 100,
        "lr": 0.0014451912800065665,
        "grad_clip_norm": 1.0,
        "spatial_batch_size": 128,
        "lambda_res": 1.0,
        "lambda_seq": 0.8,
        "lambda_nonneg": 0.0,
        "include_fixed_monitor_points": True,
        "pinn_width": 128,
        "pinn_depth": 6,
        "pinn_activation": "silu",
        "pinn_fourier_features": 32,
        "pinn_fourier_sigma": 3.0,
        "pinn_residual": "discrete_explicit",
        "pinn_temperature_scale_c": 25.0,
        "pinn_autograd_subbatch": 0,  # TODO: add autograd subbatching for PINN if CUDA OOM occurs.
        "pinnmamba_profile": "BASE",
        "ppim_profile": "BASE",
        "ppim_q_conditioned": True,
        "ppim_pennes_decay_init": True,
        "ppim_dt_init_s": 1.0,
        "ppim_q_norm_eps": 1e-12,
        "ppim_q_norm_scale": 0.0,

        # eval / plotting
        "eval_batch_spatial": 2048,
        "eval_batch_starts": 16,
        "make_plots": True,
    }
    return config


def _set_time_config(config: dict[str, Any], time_s: int) -> None:
    if int(time_s) <= 0:
        raise ValueError(f"time must be positive, got {time_s}")
    if float(config["dt"]) <= 0.0:
        raise ValueError(f"dt must be positive, got {config['dt']}")

    step_count_float = float(time_s) / float(config["dt"])
    n_time_steps = int(round(step_count_float))
    if not math.isclose(step_count_float, float(n_time_steps), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"time={time_s} must be divisible by dt={config['dt']}")

    total_tokens = n_time_steps + 1
    sequence_length = int(config["sequence_length"])
    if total_tokens < sequence_length:
        raise ValueError(
            f"time={time_s} gives {total_tokens} time tokens, "
            f"but sequence length is {sequence_length}"
        )

    config["time_s"] = int(time_s)
    config["n_time_steps"] = n_time_steps
    config["time_scale_s"] = float(time_s)
    config["start_min"] = 0
    config["start_max"] = total_tokens - sequence_length
    config["num_step"] = sequence_length


def get_config(time_s: int = 300) -> dict[str, Any]:
    config = deepcopy(_base_config())
    _set_time_config(config, int(time_s))
    return config
