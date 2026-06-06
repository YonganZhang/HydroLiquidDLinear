"""HydroLiquidDLinear model.

The architecture combines a DLinear trend-seasonal trunk, a compact CfC
liquid residual branch, and a module-temperature physics head regularised by
a simplified water-thermal balance.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC


class MovingAverage(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size <= 1:
            return x
        pad = (self.kernel_size - 1) // 2
        x_t = x.transpose(1, 2)
        x_pad = F.pad(x_t, (pad, pad), mode="replicate")
        trend = F.avg_pool1d(x_pad, kernel_size=self.kernel_size, stride=1)
        return trend.transpose(1, 2)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_average = MovingAverage(kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_average(x)
        seasonal = x - trend
        return trend, seasonal


class HydroLiquidDLinear(nn.Module):
    """DLinear trunk plus CfC residual with a water-thermal physics head."""

    def __init__(
        self,
        n_features: int,
        n_horizons: int = 2,
        lookback: int = 48,
        kernel_size: int = 9,
        cfc_hidden: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lookback = lookback
        self.n_horizons = n_horizons
        self.decomp = SeriesDecomposition(kernel_size)
        self.linear_trend = nn.Linear(lookback * n_features, n_horizons)
        self.linear_seasonal = nn.Linear(lookback * n_features, n_horizons)
        self.cfc = CfC(input_size=n_features, units=cfc_hidden, return_sequences=False)
        self.cfc_dropout = nn.Dropout(dropout)
        self.cfc_head = nn.Sequential(
            nn.Linear(cfc_hidden, cfc_hidden),
            nn.GELU(),
            nn.Linear(cfc_hidden, n_horizons),
        )
        self.physics_head = nn.Sequential(
            nn.Linear(cfc_hidden, cfc_hidden // 2),
            nn.GELU(),
            nn.Linear(cfc_hidden // 2, 1),
        )
        init_logit = torch.tensor([0.0, -1.5]) if n_horizons == 2 else torch.zeros(n_horizons)
        self.fusion_logit = nn.Parameter(init_logit)
        self.phys_alpha = nn.Parameter(torch.tensor(0.5))
        self.phys_beta = nn.Parameter(torch.tensor(0.5))
        self.phys_gamma = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, _ = x.shape
        trend, seasonal = self.decomp(x)
        y_linear = self.linear_trend(trend.reshape(batch, -1)) + self.linear_seasonal(seasonal.reshape(batch, -1))
        h, _ = self.cfc(x)
        h = self.cfc_dropout(h)
        y_residual = self.cfc_head(h)
        t_module = self.physics_head(h).squeeze(-1)
        fusion_weight = torch.sigmoid(self.fusion_logit)
        y_power = y_linear + fusion_weight.unsqueeze(0) * y_residual
        return y_power, t_module

    def physics_residual(self, x_window: torch.Tensor, t_mod_pred: torch.Tensor, feature_index: dict[str, int]) -> torch.Tensor:
        idx_irr = feature_index.get("FSPIRR", feature_index.get("FPOAI1", 0))
        idx_air = feature_index.get("FPVDBT", 1)
        idx_low = feature_index.get("WTPLOW", 2)
        idx_mid = feature_index.get("WTPMID", idx_low)
        idx_deep = feature_index.get("WTPDEP", idx_low)
        last = x_window[:, -1, :]
        irradiance = last[:, idx_irr]
        air_temp = last[:, idx_air]
        water_temp = (last[:, idx_low] + last[:, idx_mid] + last[:, idx_deep]) / 3.0
        reference_temp = (
            self.phys_alpha * irradiance
            + self.phys_beta * air_temp
            + self.phys_gamma * water_temp
        ) / (self.phys_alpha.abs() + self.phys_beta.abs() + self.phys_gamma.abs() + 1e-6)
        return (t_mod_pred - reference_temp) ** 2

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
