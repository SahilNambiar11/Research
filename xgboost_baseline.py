"""Utilities for the saved XGBoost Black-Scholes delta baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from engine import OptionDataset


def make_xgboost_features(dataset: OptionDataset, risk_free_rate: float) -> np.ndarray:
    """Build XGBoost features in the required order: [S, K, T, r, sigma]."""

    spot = dataset.x[:, 0]
    strike = dataset.x[:, 1]
    volatility = dataset.x[:, 2]
    maturity = dataset.x[:, 3]
    rate = np.full_like(spot, risk_free_rate, dtype=np.float32)
    return np.column_stack((spot, strike, maturity, rate, volatility)).astype(np.float32)


def build_xgboost_regressor(seed: int) -> XGBRegressor:
    """Create a deterministic sklearn-compatible XGBoost regressor."""

    return XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )


def load_xgboost_model(path: Path) -> XGBRegressor:
    """Load a saved XGBRegressor JSON artifact for inference only."""

    model = XGBRegressor()
    model.load_model(path)
    return model
