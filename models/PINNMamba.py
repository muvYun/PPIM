from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from core.util import get_clones

PROFILES = {
    "BASE": dict(d_model=32, dim_inner=32, dt_rank=8, d_state=8, hidden_d_ff=512, num_layer=1),
}
DEFAULT_PROFILE = "BASE"


class SSM(nn.Module):
    def __init__(self, in_features: int, dt_rank: int, dim_inner: int, d_state: int) -> None:
        super().__init__()
        self.dt_rank = dt_rank
        self.dim_inner = dim_inner
        self.d_state = d_state

        self.delta_bc_layer = nn.Linear(in_features, dt_rank + 2 * d_state, bias=True)
        self.dt_projection_layer = nn.Linear(dt_rank, dim_inner, bias=True)

        self.log_state_decay = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(dim_inner, 1))
        )
        self.skip_scale = nn.Parameter(torch.ones(dim_inner))

    def forward(self, sequence_features: torch.Tensor) -> torch.Tensor:
        state_decay = -torch.exp(self.log_state_decay.float())
        skip_scale = self.skip_scale.float()

        delta_bc = self.delta_bc_layer(sequence_features)
        delta, input_projection, output_projection = torch.split(
            delta_bc,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        delta = F.softplus(self.dt_projection_layer(delta))

        return self.selective_scan_seq(
            sequence_features,
            delta,
            state_decay,
            input_projection,
            output_projection,
            skip_scale,
        )

    def selective_scan_seq(
        self,
        sequence_features: torch.Tensor,
        delta: torch.Tensor,
        state_decay: torch.Tensor,
        input_projection: torch.Tensor,
        output_projection: torch.Tensor,
        skip_scale: torch.Tensor,
    ) -> torch.Tensor:
        _, sequence_length, _ = sequence_features.shape

        delta_expanded = delta.unsqueeze(-1)
        input_drive = input_projection.unsqueeze(2) * sequence_features.unsqueeze(-1)

        state_transition = torch.exp(delta_expanded * state_decay)
        input_update = delta_expanded * input_drive

        state = torch.zeros(
            sequence_features.size(0),
            self.dim_inner,
            self.d_state,
            device=sequence_features.device,
            dtype=sequence_features.dtype,
        )
        states = []

        for time_index in range(sequence_length):
            state = state_transition[:, time_index] * state + input_update[:, time_index]
            states.append(state)

        stacked_states = torch.stack(states, dim=1)
        return (stacked_states @ output_projection.unsqueeze(-1)).squeeze(-1) + skip_scale * sequence_features


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, dt_rank: int = 32, dim_inner: int | None = None, d_state: int | None = None):
        super().__init__()
        self.ssm = SSM(d_model, dt_rank, dim_inner, d_state)
        self.act1 = nn.SiLU()
        self.act2 = nn.SiLU()
        self.z_proj = nn.Linear(d_model, d_model)
        self.x_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.softplus = nn.Softplus()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states

        gate = self.z_proj(hidden_states)
        gate = self.act1(gate)

        projected_states = self.x_proj(hidden_states)
        projected_states = rearrange(projected_states, "b s d -> b d s")
        projected_states = self.softplus(self.conv1d(projected_states))
        projected_states = rearrange(projected_states, "b d s -> b s d")

        projected_states = self.act2(projected_states)
        projected_states = self.ssm(projected_states)

        output = projected_states * gate
        output = self.out_proj(output)
        return residual + output


class Encoder(nn.Module):
    def __init__(self, d_model: int, num_layers: int, dt_rank: int, dim_inner: int, d_state: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layers = get_clones(
            EncoderLayer(
                d_model=d_model,
                dt_rank=dt_rank,
                dim_inner=dim_inner,
                d_state=d_state,
            ),
            num_layers,
        )
        self.act = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer_index in range(self.num_layers):
            hidden_states = self.layers[layer_index](hidden_states)
        return self.act(hidden_states)


class Model(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 1, profile: str | None = None) -> None:
        super().__init__()

        if profile is None:
            profile = DEFAULT_PROFILE
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile: {profile}. Choose one of {list(PROFILES.keys())}")

        profile_config = PROFILES[profile]
        d_model = profile_config["d_model"]
        dim_inner = profile_config["dim_inner"]
        dt_rank = profile_config["dt_rank"]
        d_state = profile_config["d_state"]
        hidden_d_ff = profile_config["hidden_d_ff"]
        num_layer = profile_config["num_layer"]

        self.linear_emb = nn.Linear(in_dim, d_model)

        self.encoder = Encoder(
            d_model=d_model,
            num_layers=num_layer,
            dt_rank=dt_rank,
            dim_inner=dim_inner,
            d_state=d_state,
        )

        self.linear_out = nn.Sequential(
            nn.Linear(d_model, hidden_d_ff),
            nn.SiLU(),
            nn.Linear(hidden_d_ff, hidden_d_ff),
            nn.SiLU(),
            nn.Linear(hidden_d_ff, out_dim),
        )

    def forward(self, spatial: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        features = torch.cat((spatial, time), dim=-1)
        hidden_states = self.linear_emb(features)
        encoded_states = self.encoder(hidden_states)
        return self.linear_out(encoded_states)
