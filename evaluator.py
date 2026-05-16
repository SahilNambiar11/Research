"""Stress-test suite for shifted option regimes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from engine import BlackScholesEngine, OptionDataset


PredictFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ShiftSpec:
    name: str
    description: str
    regimes: dict[str, tuple[float, float] | tuple[tuple[float, float], ...]]


SHIFT_SPECS: tuple[ShiftSpec, ...] = (
    ShiftSpec(
        name="shift_a_volatility",
        description="Train sigma in [0.1, 0.3], test sigma in [0.4, 0.8].",
        regimes={"volatility": (0.4, 0.8)},
    ),
    ShiftSpec(
        name="shift_b_maturity",
        description="Train T in [0.1, 1.0], test T in [0.01, 0.05].",
        regimes={"maturity": (0.01, 0.05)},
    ),
    ShiftSpec(
        name="shift_c_moneyness",
        description="Train S/K in [0.8, 1.2], test S/K in [0.5, 0.7] U [1.3, 1.5].",
        regimes={"moneyness": ((0.5, 0.7), (1.3, 1.5))},
    ),
)


TRAIN_REGIME: dict[str, tuple[float, float]] = {
    "strike": (80.0, 120.0),
    "moneyness": (0.8, 1.2),
    "volatility": (0.1, 0.3),
    "maturity": (0.1, 1.0),
}


def simulate_distributional_shift(
    engine: BlackScholesEngine,
    n_samples: int,
    seed: int = 123,
) -> dict[str, OptionDataset]:
    """Generate out-of-distribution test sets for the three target shifts."""

    datasets: dict[str, OptionDataset] = {}
    for idx, spec in enumerate(SHIFT_SPECS):
        regimes = dict(TRAIN_REGIME)
        regimes.update(spec.regimes)
        datasets[spec.name] = engine.generate_dataset(
            n_samples=n_samples,
            regimes=regimes,
            seed=seed + idx,
        )
    return datasets


def predict_torch_model(
    model: torch.nn.Module,
    x_scaled: np.ndarray,
    bs_delta: np.ndarray | None = None,
    batch_size: int = 8192,
    device: str = "cpu",
) -> np.ndarray:
    """Run batched inference for vanilla or residual PyTorch models."""

    model.eval()
    x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32)
    if bs_delta is None:
        dataset = TensorDataset(x_tensor)
    else:
        bs_tensor = torch.as_tensor(bs_delta, dtype=torch.float32)
        dataset = TensorDataset(x_tensor, bs_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            if bs_delta is None:
                pred = model(batch[0].to(device))
            else:
                pred = model(batch[0].to(device), batch[1].to(device))
            preds.append(pred.detach().cpu().numpy())
    return np.concatenate(preds).astype(np.float32)


def evaluate_predictions(
    model_name: str,
    shift_name: str,
    dataset: OptionDataset,
    predictions: np.ndarray,
) -> dict[str, float | str]:
    """Compute scalar robustness metrics for one model and one shift."""

    return {
        "model": model_name,
        "shift": shift_name,
        "mae": float(mean_absolute_error(dataset.delta, predictions)),
        "mse": float(mean_squared_error(dataset.delta, predictions)),
        "max_abs_error": float(np.max(np.abs(dataset.delta - predictions))),
    }


def make_error_surface_frame(
    model_name: str,
    shift_name: str,
    dataset: OptionDataset,
    predictions: np.ndarray,
    bins: int = 20,
) -> pd.DataFrame:
    """Bin prediction errors by moneyness and volatility for 3D plotting."""

    spot = dataset.x[:, 0]
    strike = dataset.x[:, 1]
    volatility = dataset.x[:, 2]
    frame = pd.DataFrame(
        {
            "model": model_name,
            "shift": shift_name,
            "moneyness": spot / strike,
            "volatility": volatility,
            "abs_error": np.abs(dataset.delta - predictions),
        }
    )
    frame["moneyness_bin"] = pd.cut(frame["moneyness"], bins=bins)
    frame["volatility_bin"] = pd.cut(frame["volatility"], bins=bins)
    grouped = (
        frame.groupby(["model", "shift", "moneyness_bin", "volatility_bin"], observed=True)
        .agg(
            mae=("abs_error", "mean"),
            moneyness=("moneyness", "mean"),
            volatility=("volatility", "mean"),
        )
        .reset_index()
    )
    return grouped[["model", "shift", "moneyness", "volatility", "mae"]]


def transform_with_training_scaler(
    scaler: StandardScaler,
    dataset: OptionDataset,
) -> np.ndarray:
    """Apply a pre-fit training scaler to a dataset without refitting it."""

    return scaler.transform(dataset.x).astype(np.float32)
