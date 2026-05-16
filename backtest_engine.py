"""Dynamic delta-hedging backtests for economic significance analysis."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.preprocessing import StandardScaler

from engine import BlackScholesEngine
from evaluator import TRAIN_REGIME, predict_torch_model, transform_with_training_scaler
from experiment_utils import append_log, create_experiment_dir, latest_multiseed_experiment, save_config
from models import ResidualApproximator, VanillaFNN
from stochastic_vol import HestonParams
from xgboost_baseline import load_xgboost_model, make_xgboost_features


EXPECTED_SEEDS = {42, 123, 456, 789, 999}
TRADING_DAYS = 252


@dataclass(frozen=True)
class PathBundle:
    spot: np.ndarray
    volatility: np.ndarray
    strike: np.ndarray
    initial_maturity: float
    risk_free_rate: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=["black_scholes", "heston", "merton"], required=True)
    parser.add_argument("--paths", type=int, default=1000)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=7777)
    parser.add_argument("--risk-free-rate", type=float, default=0.02)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-bs", action="store_true", default=True)
    return parser.parse_args()


def load_training_scaler(path: Path) -> StandardScaler:
    with path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(metadata["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(metadata["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


def latest_full_multiseed_experiment(results_dir: Path) -> Path:
    root = results_dir / "experiments"
    if not root.exists():
        raise FileNotFoundError("No experiment folder found. Run main.py --multi-seed first.")

    def has_expected_seed_artifacts(path: Path) -> bool:
        return all(
            (path / f"seed_{seed}" / "residual_approximator.pt").exists()
            and (path / f"seed_{seed}" / "vanilla_fnn.pt").exists()
            and (path / f"seed_{seed}" / "scaler_metadata.json").exists()
            for seed in EXPECTED_SEEDS
        )

    candidates = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.stat().st_mtime)
    for path in reversed(candidates):
        config_path = path / "config.json"
        runtime_mode = None
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as fh:
                runtime_mode = json.load(fh).get("runtime_mode")
        if (path.name.endswith("_multiseed") or runtime_mode == "multiseed") and has_expected_seed_artifacts(path):
            return path

    fallback = latest_multiseed_experiment(results_dir)
    if fallback is not None and has_expected_seed_artifacts(fallback):
        return fallback
    raise FileNotFoundError("No full multiseed experiment with seeds 42,123,456,789,999 was found.")


def load_seed_models(seed_dir: Path, device: str) -> dict[str, torch.nn.Module]:
    residual = ResidualApproximator()
    residual.load_state_dict(torch.load(seed_dir / "residual_approximator.pt", map_location=device))
    residual.to(device)
    residual.eval()

    vanilla = VanillaFNN()
    vanilla.load_state_dict(torch.load(seed_dir / "vanilla_fnn.pt", map_location=device))
    vanilla.to(device)
    vanilla.eval()
    return {"ResidualApproximator": residual, "VanillaFNN": vanilla}


def simulate_heston_paths(
    n_paths: int,
    n_days: int,
    risk_free_rate: float,
    seed: int,
) -> PathBundle:
    rng = np.random.default_rng(seed)
    params = HestonParams(risk_free_rate=risk_free_rate)
    dt = 1.0 / TRADING_DAYS
    strike = rng.uniform(*TRAIN_REGIME["strike"], size=n_paths)
    moneyness = rng.uniform(*TRAIN_REGIME["moneyness"], size=n_paths)
    spot = np.empty((n_paths, n_days + 1), dtype=np.float64)
    variance = np.empty_like(spot)
    spot[:, 0] = strike * moneyness
    initial_vol = rng.uniform(*TRAIN_REGIME["volatility"], size=n_paths)
    variance[:, 0] = initial_vol**2
    rho_scale = np.sqrt(max(1.0 - params.rho**2, 0.0))

    for day in range(n_days):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        z_var = params.rho * z1 + rho_scale * z2
        v_pos = np.maximum(variance[:, day], 0.0)
        sqrt_v = np.sqrt(v_pos)
        spot[:, day + 1] = spot[:, day] * np.maximum(
            1.0 + risk_free_rate * dt + sqrt_v * np.sqrt(dt) * z1,
            1e-8,
        )
        variance[:, day + 1] = (
            variance[:, day]
            + params.kappa * (params.theta - v_pos) * dt
            + params.xi * sqrt_v * np.sqrt(dt) * z_var
        )

    return PathBundle(
        spot=spot,
        volatility=np.sqrt(np.maximum(variance, 1e-12)),
        strike=strike,
        initial_maturity=n_days / TRADING_DAYS,
        risk_free_rate=risk_free_rate,
    )


def simulate_black_scholes_paths(
    n_paths: int,
    n_days: int,
    risk_free_rate: float,
    seed: int,
) -> PathBundle:
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    strike = rng.uniform(*TRAIN_REGIME["strike"], size=n_paths)
    moneyness = rng.uniform(*TRAIN_REGIME["moneyness"], size=n_paths)
    sigma = rng.uniform(*TRAIN_REGIME["volatility"], size=n_paths)
    spot = np.empty((n_paths, n_days + 1), dtype=np.float64)
    spot[:, 0] = strike * moneyness

    drift = risk_free_rate - 0.5 * sigma**2
    for day in range(n_days):
        z = rng.standard_normal(n_paths)
        spot[:, day + 1] = spot[:, day] * np.exp(drift * dt + sigma * np.sqrt(dt) * z)

    volatility = np.repeat(sigma[:, None], n_days + 1, axis=1)
    return PathBundle(
        spot=spot,
        volatility=volatility,
        strike=strike,
        initial_maturity=n_days / TRADING_DAYS,
        risk_free_rate=risk_free_rate,
    )


def simulate_merton_paths(
    n_paths: int,
    n_days: int,
    risk_free_rate: float,
    seed: int,
) -> PathBundle:
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    lambda_jump = 0.75
    mu_j = -0.10
    sigma_j = 0.25
    jump_compensator = np.exp(mu_j + 0.5 * sigma_j**2) - 1.0
    strike = rng.uniform(*TRAIN_REGIME["strike"], size=n_paths)
    moneyness = rng.uniform(*TRAIN_REGIME["moneyness"], size=n_paths)
    sigma = rng.uniform(*TRAIN_REGIME["volatility"], size=n_paths)
    spot = np.empty((n_paths, n_days + 1), dtype=np.float64)
    spot[:, 0] = strike * moneyness

    drift = risk_free_rate - lambda_jump * jump_compensator - 0.5 * sigma**2
    for day in range(n_days):
        z = rng.standard_normal(n_paths)
        jump_counts = rng.poisson(lambda_jump * dt, size=n_paths)
        jump_z = rng.standard_normal(n_paths)
        log_jump = jump_counts * mu_j + np.sqrt(jump_counts) * sigma_j * jump_z
        spot[:, day + 1] = spot[:, day] * np.exp(drift * dt + sigma * np.sqrt(dt) * z + log_jump)

    volatility = np.repeat(sigma[:, None], n_days + 1, axis=1)
    return PathBundle(
        spot=spot,
        volatility=volatility,
        strike=strike,
        initial_maturity=n_days / TRADING_DAYS,
        risk_free_rate=risk_free_rate,
    )


def make_option_dataset(bundle: PathBundle, day: int) -> tuple[np.ndarray, np.ndarray]:
    remaining = max((bundle.spot.shape[1] - 1 - day) / TRADING_DAYS, 1.0 / TRADING_DAYS)
    maturity = np.full(bundle.strike.shape, remaining, dtype=np.float64)
    x = np.column_stack(
        (
            bundle.spot[:, day],
            bundle.strike,
            bundle.volatility[:, day],
            maturity,
        )
    ).astype(np.float32)
    bs_delta = BlackScholesEngine(bundle.risk_free_rate).calc_delta(
        x[:, 0],
        x[:, 1],
        x[:, 2],
        x[:, 3],
    ).astype(np.float32)
    return x, bs_delta


def model_delta(
    model_name: str,
    model: Any,
    x: np.ndarray,
    bs_delta: np.ndarray,
    scaler: StandardScaler | None,
    risk_free_rate: float,
    device: str,
) -> np.ndarray:
    if model_name == "BlackScholes":
        return bs_delta
    if model_name == "XGBoost":
        synthetic = type("SyntheticDataset", (), {"x": x})()
        return np.asarray(model.predict(make_xgboost_features(synthetic, risk_free_rate)), dtype=np.float32)

    if scaler is None:
        raise ValueError("PyTorch models require a training scaler.")
    x_scaled = scaler.transform(x).astype(np.float32)
    if model_name == "ResidualApproximator":
        return predict_torch_model(model, x_scaled, bs_delta, batch_size=8192, device=device)
    return predict_torch_model(model, x_scaled, None, batch_size=8192, device=device)


def hedging_errors(
    bundle: PathBundle,
    model_name: str,
    model: Any,
    scaler: StandardScaler | None,
    device: str,
) -> np.ndarray:
    engine = BlackScholesEngine(bundle.risk_free_rate)
    n_paths, n_steps_plus_one = bundle.spot.shape
    n_days = n_steps_plus_one - 1
    x0, bs_delta0 = make_option_dataset(bundle, day=0)
    premium = engine.calc_price(x0[:, 0], x0[:, 1], x0[:, 2], x0[:, 3])
    delta = model_delta(model_name, model, x0, bs_delta0, scaler, bundle.risk_free_rate, device)
    cash = premium - delta * bundle.spot[:, 0]

    for day in range(1, n_days):
        cash *= np.exp(bundle.risk_free_rate / TRADING_DAYS)
        x_day, bs_delta = make_option_dataset(bundle, day=day)
        new_delta = model_delta(model_name, model, x_day, bs_delta, scaler, bundle.risk_free_rate, device)
        cash -= (new_delta - delta) * bundle.spot[:, day]
        delta = new_delta

    cash *= np.exp(bundle.risk_free_rate / TRADING_DAYS)
    portfolio = cash + delta * bundle.spot[:, -1]
    payoff = np.maximum(bundle.spot[:, -1] - bundle.strike, 0.0)
    return portfolio - payoff


def metric_row(model: str, seed: int, regime: str, errors: np.ndarray) -> dict[str, float | str | int]:
    losses = -errors
    return {
        "model": model,
        "seed": seed,
        "regime": regime,
        "mean_hedging_error": float(np.mean(errors)),
        "std_hedging_error": float(np.std(errors, ddof=1)),
        "var_95_tail_loss": float(np.quantile(losses, 0.95)),
        "var_99_tail_loss": float(np.quantile(losses, 0.99)),
        "worst_observed_loss": float(np.max(losses)),
        "mean_absolute_hedging_error": float(np.mean(np.abs(errors))),
    }


def plot_histogram(errors: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        data=errors,
        x="hedging_error",
        hue="model",
        stat="density",
        common_norm=False,
        bins=50,
        alpha=0.45,
        ax=ax,
    )
    if "hedging_merton" in output_path.parent.name:
        ax.set_xlim(-8, 4)
        ax.set_title(
            "Terminal Hedging Error Distribution\n"
            "central range shown; extreme tail losses reported separately",
            fontsize=16,
        )
    else:
        ax.set_title("Terminal Hedging Error Distribution", fontsize=16)
    ax.set_xlabel("Hedging Error", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title(legend.get_title().get_text(), prop={"size": 12})
        for text in legend.get_texts():
            text.set_fontsize(12)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_tail_risk(metrics: pd.DataFrame, output_path: Path) -> None:
    plot_data = metrics.melt(
        id_vars=["model"],
        value_vars=["var_95_tail_loss", "var_99_tail_loss"],
        var_name="tail_metric",
        value_name="tail_loss",
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_data, x="model", y="tail_loss", hue="tail_metric", ax=ax)
    ax.set_title("Tail Loss Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Tail Loss")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_summary(metrics: pd.DataFrame, output_path: Path) -> None:
    plot_data = metrics.melt(
        id_vars=["model"],
        value_vars=["mean_hedging_error", "std_hedging_error"],
        var_name="metric",
        value_name="value",
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_data, x="model", y="value", hue="metric", ax=ax)
    ax.set_title("Hedging Error Mean and Volatility")
    ax.set_xlabel("Model")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    experiment_name, experiment_dir = create_experiment_dir(
        args.results_dir,
        mode=f"hedging_{args.regime}",
        experiment_name=args.experiment_name,
    )
    multiseed_dir = latest_full_multiseed_experiment(args.results_dir)
    xgb_path = args.results_dir / "xgboost_model.json"
    if not xgb_path.exists():
        latest_xgb = args.results_dir / "experiments"
        for candidate in sorted(latest_xgb.glob("*/xgboost_model.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            xgb_path = candidate
            break

    save_config(
        experiment_dir,
        {
            "experiment_name": experiment_name,
            "runtime_mode": "hedging_backtest",
            "regime": args.regime,
            "source_multiseed_experiment": str(multiseed_dir),
            "seeds_used": sorted(EXPECTED_SEEDS),
            "model_types": ["VanillaFNN", "ResidualApproximator", "XGBoost", "BlackScholes"],
            "sample_sizes": {"paths": args.paths, "days": args.days},
            "ood_regimes_used": [args.regime],
            "risk_free_rate": args.risk_free_rate,
        },
    )
    append_log(experiment_dir, f"created experiment {experiment_name}")

    if args.regime == "black_scholes":
        bundle = simulate_black_scholes_paths(args.paths, args.days, args.risk_free_rate, args.seed)
    elif args.regime == "heston":
        bundle = simulate_heston_paths(args.paths, args.days, args.risk_free_rate, args.seed)
    else:
        bundle = simulate_merton_paths(args.paths, args.days, args.risk_free_rate, args.seed)

    rows: list[dict[str, float | str | int]] = []
    error_frames: list[pd.DataFrame] = []

    for seed in sorted(EXPECTED_SEEDS):
        seed_dir = multiseed_dir / f"seed_{seed}"
        scaler = load_training_scaler(seed_dir / "scaler_metadata.json")
        models = load_seed_models(seed_dir, args.device)
        for model_name, model in models.items():
            errors = hedging_errors(bundle, model_name, model, scaler, args.device)
            rows.append(metric_row(model_name, seed, args.regime, errors))
            error_frames.append(pd.DataFrame({"model": model_name, "seed": seed, "hedging_error": errors}))

    if xgb_path.exists():
        xgb = load_xgboost_model(xgb_path)
        errors = hedging_errors(bundle, "XGBoost", xgb, None, args.device)
        rows.append(metric_row("XGBoost", -1, args.regime, errors))
        error_frames.append(pd.DataFrame({"model": "XGBoost", "seed": -1, "hedging_error": errors}))

    if args.include_bs:
        errors = hedging_errors(bundle, "BlackScholes", None, None, args.device)
        rows.append(metric_row("BlackScholes", -1, args.regime, errors))
        error_frames.append(pd.DataFrame({"model": "BlackScholes", "seed": -1, "hedging_error": errors}))

    seed_metrics = pd.DataFrame(rows)
    metrics = (
        seed_metrics.groupby(["model", "regime"], observed=True)
        .agg(
            mean_hedging_error=("mean_hedging_error", "mean"),
            std_hedging_error=("std_hedging_error", "mean"),
            var_95_tail_loss=("var_95_tail_loss", "mean"),
            var_99_tail_loss=("var_99_tail_loss", "mean"),
            worst_observed_loss=("worst_observed_loss", "mean"),
            mean_absolute_hedging_error=("mean_absolute_hedging_error", "mean"),
        )
        .reset_index()
    )
    errors = pd.concat(error_frames, ignore_index=True)
    seed_metrics.to_csv(experiment_dir / "hedging_seed_metrics.csv", index=False)
    metrics.to_csv(experiment_dir / "hedging_metrics.csv", index=False)
    errors.to_csv(experiment_dir / "hedging_errors.csv", index=False)

    plot_histogram(errors, experiment_dir / "hedging_pnl_histogram.png")
    plot_tail_risk(metrics, experiment_dir / "tail_risk_comparison.png")
    plot_summary(metrics, experiment_dir / "hedging_summary_plot.png")

    append_log(experiment_dir, "completed hedging backtest")
    print(metrics.to_string(index=False))
    print(f"\nExperiment folder: {experiment_dir}")


if __name__ == "__main__":
    main()
