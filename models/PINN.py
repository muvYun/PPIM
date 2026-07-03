from __future__ import annotations

import torch
import torch.nn as nn

SUPPORTED_ACTIVATIONS = ("tanh", "silu")


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported PINN activation={name!r}. Choose one of {SUPPORTED_ACTIVATIONS}.")


class PINNModel(nn.Module):
    """Fourier-feature Pennes bioheat PINN baseline.

    Spatial coordinates are lifted with random Fourier features, while time is
    passed directly. The hard IC/BC transform and Pennes residual are handled
    in the training loop.
    """

    def __init__(
        self,
        in_dim: int = 4,
        out_dim: int = 1,
        width: int = 128,
        depth: int = 6,
        activation: str = "silu",
        fourier_features: int = 32,
        fourier_sigma: float = 3.0,
    ) -> None:
        super().__init__()
        if in_dim != 4:
            raise ValueError(f"PINNModel expects in_dim=4 for (x,y,z,t), got {in_dim}")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if fourier_features <= 0:
            raise ValueError(f"fourier_features must be > 0, got {fourier_features}")

        self.fourier_features = int(fourier_features)
        self.fourier_sigma = float(fourier_sigma)
        self.register_buffer("fourier_basis", self.fourier_sigma * torch.randn(3, self.fourier_features))

        feature_dim = in_dim + 2 * self.fourier_features
        layers: list[nn.Module] = [nn.Linear(feature_dim, width), _activation(activation)]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), _activation(activation)]
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, spatial: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        fourier_projection = 2.0 * torch.pi * torch.matmul(spatial, self.fourier_basis)
        features = torch.cat(
            (spatial, t, torch.sin(fourier_projection), torch.cos(fourier_projection)),
            dim=-1,
        )
        return self.net(features)
