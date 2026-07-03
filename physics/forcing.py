from __future__ import annotations

import math
import torch


def coords_model_to_phys(coords_model: torch.Tensor, config: dict) -> torch.Tensor:
    coords = coords_model.clone()
    coords[..., :3] = coords[..., :3] * float(config["space_scale_cm"])
    coords[..., 3:4] = coords[..., 3:4] * float(config["time_scale_s"])
    return coords


def absorbed_power_w(config: dict) -> float:
    return float(config["power_w"]) * float(config["power_absorption_fraction"])


def gaussian_source_volume_cm3(config: dict) -> float:
    sigma_x = float(config["q_sigma_x"])
    sigma_y = float(config["q_sigma_y"])
    sigma_z = float(config["q_sigma_z"])
    source_length = float(config["source_z_max"]) - float(config["source_z_min"])
    sqrt_2pi = math.sqrt(2.0 * math.pi)
    return sqrt_2pi * sigma_x * sqrt_2pi * sigma_y * (source_length + sqrt_2pi * sigma_z)


def gaussian_q_peak(config: dict) -> float:
    return absorbed_power_w(config) / (float(config["C"]) * gaussian_source_volume_cm3(config))


def gaussian_q_forcing(coords_model_seq: torch.Tensor, config: dict) -> torch.Tensor:
    """SAR-like Gaussian surrogate source in degC/s."""
    coords = coords_model_to_phys(coords_model_seq, config)
    x_cm = coords[..., 0:1]
    y_cm = coords[..., 1:2]
    z_cm = coords[..., 2:3]
    time_s = coords[..., 3:4]

    source_x = float(config["source_x"])
    source_y = float(config["source_y"])
    z_min = float(config["source_z_min"])
    z_max = float(config["source_z_max"])
    sigma_x = float(config["q_sigma_x"])
    sigma_y = float(config["q_sigma_y"])
    sigma_z = float(config["q_sigma_z"])

    x_exponent = ((x_cm - source_x) / sigma_x) ** 2
    y_exponent = ((y_cm - source_y) / sigma_y) ** 2
    z_distance_to_segment = torch.clamp(z_min - z_cm, min=0.0) + torch.clamp(z_cm - z_max, min=0.0)
    z_exponent = (z_distance_to_segment / sigma_z) ** 2

    active_time_mask = ((time_s >= float(config["t_min"])) & (time_s <= float(config["time_s"]))).to(coords.dtype)
    return gaussian_q_peak(config) * torch.exp(-0.5 * (x_exponent + y_exponent + z_exponent)) * active_time_mask


def q_forcing_at(coords_model: torch.Tensor, config: dict) -> torch.Tensor:
    return gaussian_q_forcing(coords_model, config)
