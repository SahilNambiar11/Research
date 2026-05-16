"""Model architectures for neural and tree-based delta approximation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class VanillaFNN(nn.Module):
    """Feed-forward neural network mapping standardized option inputs to delta."""

    def __init__(self, input_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ResidualApproximator(nn.Module):
    """Hybrid residual model anchored to analytical Black-Scholes delta.

    The model receives the same standardized market inputs as the vanilla FNN
    plus the analytical Black-Scholes delta. Instead of learning the full map
    ``f(S, K, sigma, T) -> Delta``, it learns a correction term:

        Delta_hat = Delta_BS + epsilon_theta(S, K, sigma, T, Delta_BS)

    In a perfectly specified Black-Scholes simulation epsilon should be close
    to zero. Under distributional shift, this architecture tests whether an
    analytical prior remains a stabilizing anchor relative to a purely neural
    approximation.
    """

    def __init__(self, input_dim: int = 5) -> None:
        super().__init__()
        self.residual_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, bs_delta: torch.Tensor) -> torch.Tensor:
        if bs_delta.ndim == 1:
            bs_delta_col = bs_delta.unsqueeze(-1)
        else:
            bs_delta_col = bs_delta
        residual_input = torch.cat((x, bs_delta_col), dim=-1)
        epsilon = self.residual_net(residual_input).squeeze(-1)
        return bs_delta_col.squeeze(-1) + epsilon


class XGBoostWrapper:
    """Thin train/predict wrapper around ``xgboost.XGBRegressor``."""

    def __init__(self, **kwargs: Any) -> None:
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for XGBoostWrapper. Install requirements.txt."
            ) from exc

        defaults: dict[str, Any] = {
            "n_estimators": 400,
            "max_depth": 5,
            "learning_rate": 0.04,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
        }
        defaults.update(kwargs)
        self.model = XGBRegressor(**defaults)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "XGBoostWrapper":
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=np.float32)
