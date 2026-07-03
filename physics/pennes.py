from __future__ import annotations

from typing import Callable, Dict

import torch

from physics.forcing import q_forcing_at


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def fd_laplacian_at(
    model_forward: Callable[[torch.Tensor], torch.Tensor],
    coords_model: torch.Tensor,
    u_center: torch.Tensor,
    config: dict,
) -> torch.Tensor:
    spacing_cm = float(config["domain_length"]) / float(int(config["grid_size"]) - 1)
    spacing_normalized = spacing_cm / float(config["space_scale_cm"])

    neighbors = []
    for dim in range(3):
        coords_plus = coords_model.clone()
        coords_minus = coords_model.clone()
        coords_plus[..., dim:dim + 1] += spacing_normalized
        coords_minus[..., dim:dim + 1] -= spacing_normalized
        neighbors.append(coords_plus)
        neighbors.append(coords_minus)

    coords_neighbors = torch.cat(neighbors, dim=0)
    u_neighbors = model_forward(coords_neighbors).reshape(6, *u_center.shape)
    neighbor_sum = (
        u_neighbors[0] + u_neighbors[1]
        + u_neighbors[2] + u_neighbors[3]
        + u_neighbors[4] + u_neighbors[5]
    )
    return (neighbor_sum - 6.0 * u_center) / (spacing_cm ** 2)


def perfusion_factor(u_delta_t: torch.Tensor, config: dict) -> torch.Tensor:
    if not bool(config.get("perfusion_shutoff", False)):
        return torch.ones_like(u_delta_t)

    threshold_delta = float(config["perfusion_shutoff_temp_c"]) - float(config["tb_celsius"])
    smoothing = float(config.get("perfusion_shutoff_smoothing_c", 0.0))
    if smoothing <= 0.0:
        return (u_delta_t < threshold_delta).to(u_delta_t.dtype)
    return torch.sigmoid((threshold_delta - u_delta_t) / smoothing)


def continuous_pennes_residual_nd(
    model_forward: Callable[[torch.Tensor], torch.Tensor],
    coords_model: torch.Tensor,
    config: dict,
) -> Dict[str, torch.Tensor]:
    coords_model = coords_model.requires_grad_(True)

    u_delta_t = model_forward(coords_model)
    temperature_scale_c = float(config["pinn_temperature_scale_c"])
    length_scale_cm = float(config["space_scale_cm"])
    time_scale_s = float(config["time_scale_s"])
    alpha = float(config["alpha"])
    beta = float(config["beta"])

    theta = u_delta_t / temperature_scale_c
    theta_grad = _grad(theta, coords_model)
    theta_t = theta_grad[..., 3:4]

    theta_x = theta_grad[..., 0:1]
    theta_y = theta_grad[..., 1:2]
    theta_z = theta_grad[..., 2:3]

    theta_xx = _grad(theta_x, coords_model)[..., 0:1]
    theta_yy = _grad(theta_y, coords_model)[..., 1:2]
    theta_zz = _grad(theta_z, coords_model)[..., 2:3]
    laplacian_theta = theta_xx + theta_yy + theta_zz

    fourier_number = alpha * time_scale_s / (length_scale_cm ** 2)
    q = q_forcing_at(coords_model, config)
    beta_factor = perfusion_factor(u_delta_t, config)
    residual = (
        theta_t
        - fourier_number * laplacian_theta
        + (beta * time_scale_s * beta_factor) * theta
        - (time_scale_s / temperature_scale_c) * q
    )
    return {
        "residual": residual,
        "u": u_delta_t,
        "theta": theta,
        "q": q,
        "perfusion_factor": beta_factor,
    }


def pennes_residual(
    model_forward: Callable[[torch.Tensor], torch.Tensor],
    coords_model_seq: torch.Tensor,
    u_seq: torch.Tensor,
    config: dict,
) -> Dict[str, torch.Tensor]:
    dt = float(config["dt"])
    alpha = float(config["alpha"])
    beta = float(config["beta"])
    scheme = str(config.get("residual_time_scheme", "explicit")).lower()

    if scheme == "explicit":
        u_base = u_seq[:, :-1, :]
        u_next = u_seq[:, 1:, :]
        coords_base = coords_model_seq[:, :-1, :]
        du_dt = (u_next - u_base) / dt
        laplacian = fd_laplacian_at(model_forward, coords_base, u_base, config)
        source = q_forcing_at(coords_base, config)
        beta_factor = perfusion_factor(u_base, config)
        perfusion = beta * beta_factor * u_base
    elif scheme == "backward":
        u_base = u_seq[:, 1:, :]
        u_prev = u_seq[:, :-1, :]
        coords_base = coords_model_seq[:, 1:, :]
        du_dt = (u_base - u_prev) / dt
        laplacian = fd_laplacian_at(model_forward, coords_base, u_base, config)
        source = q_forcing_at(coords_base, config)
        beta_factor = perfusion_factor(u_base, config)
        perfusion = beta * beta_factor * u_base
    else:
        raise ValueError(f"Unsupported residual_time_scheme={scheme!r}")

    residual = du_dt - alpha * laplacian + perfusion - source
    return {
        "residual": residual,
        "du_dt": du_dt,
        "lap": laplacian,
        "diffusion": alpha * laplacian,
        "perfusion": perfusion,
        "perfusion_factor": beta_factor,
        "q": source,
    }
