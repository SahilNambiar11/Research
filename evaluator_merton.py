"""Evaluate trained seed models under a Merton jump-diffusion OOD regime."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from engine import BlackScholesEngine, OptionDataset
from experiment_utils import (
    append_log,
    copy_artifact,
    create_experiment_dir,
    latest_experiment_with_files,
    latest_multiseed_experiment,
    legacy_dir_with_files,
    save_config,
)
from evaluator import TRAIN_REGIME, predict_torch_model, transform_with_training_scaler
from models import ResidualApproximator, VanillaFNN
from plots import plot_id_vs_merton_comparison, plot_merton_error_heatmap
from xgboost_baseline import load_xgboost_model, make_xgboost_features


class MertonDataset(NamedTuple):
    option_data: OptionDataset
    jump_intensity: np.ndarray
    merton_price: np.ndarray
    merton_price_up: np.ndarray
    merton_price_down: np.ndarray


@dataclass(frozen=True)
class MertonParams:
    risk_free_rate: float = 0.02
    lambda_range: tuple[float, float] = (0.25, 1.50)
    mu_j: float = -0.10
    sigma_j: float = 0.25

    @property
    def jump_compensator(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0)


@dataclass(frozen=True)
class MertonSimulator:
    """Monte Carlo Merton simulator with finite-difference delta targets."""

    params: MertonParams = MertonParams()
    n_paths: int = 4096
    n_steps: int = 64
    bump_fraction: float = 0.01
    n_jobs: int = -1

    def generate_dataset(
        self,
        n_samples: int,
        regimes: dict[str, tuple[float, float]] | None = None,
        seed: int = 13_337,
    ) -> MertonDataset:
        cfg: dict[str, tuple[float, float]] = {
            "strike": (80.0, 120.0),
            "moneyness": (0.8, 1.2),
            "volatility": (0.1, 0.3),
            "maturity": (0.1, 1.0),
        }
        if regimes:
            cfg.update(regimes)

        rng = np.random.default_rng(seed)
        strike = rng.uniform(*cfg["strike"], size=n_samples)
        moneyness = rng.uniform(*cfg["moneyness"], size=n_samples)
        spot = strike * moneyness
        volatility = rng.uniform(*cfg["volatility"], size=n_samples)
        maturity = rng.uniform(*cfg["maturity"], size=n_samples)
        jump_intensity = rng.uniform(*self.params.lambda_range, size=n_samples)

        chunk_count = max(1, min(4, n_samples))
        chunks = np.array_split(np.arange(n_samples), chunk_count)
        seeds = rng.integers(0, np.iinfo(np.int32).max, size=len(chunks))

        results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._simulate_chunk)(
                seed=int(chunk_seed),
                spot=spot[index],
                strike=strike[index],
                volatility=volatility[index],
                maturity=maturity[index],
                jump_intensity=jump_intensity[index],
            )
            for index, chunk_seed in zip(chunks, seeds)
            if len(index) > 0
        )

        price = np.concatenate([item[0] for item in results])
        price_up = np.concatenate([item[1] for item in results])
        price_down = np.concatenate([item[2] for item in results])
        delta = np.concatenate([item[3] for item in results])

        bs_engine = BlackScholesEngine(risk_free_rate=self.params.risk_free_rate)
        bs_delta = bs_engine.calc_delta(spot, strike, volatility, maturity)
        x = np.column_stack((spot, strike, volatility, maturity)).astype(np.float32)
        option_data = OptionDataset(
            x=x,
            delta=delta.astype(np.float32),
            price=price.astype(np.float32),
            bs_delta=bs_delta.astype(np.float32),
        )
        return MertonDataset(
            option_data=option_data,
            jump_intensity=jump_intensity.astype(np.float32),
            merton_price=price.astype(np.float32),
            merton_price_up=price_up.astype(np.float32),
            merton_price_down=price_down.astype(np.float32),
        )

    def _simulate_chunk(
        self,
        seed: int,
        spot: np.ndarray,
        strike: np.ndarray,
        volatility: np.ndarray,
        maturity: np.ndarray,
        jump_intensity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_options = spot.shape[0]
        dt = maturity[:, None] / self.n_steps
        sqrt_dt = np.sqrt(dt)
        terminal_factor = np.ones((n_options, self.n_paths), dtype=np.float64)
        drift = (
            self.params.risk_free_rate
            - jump_intensity[:, None] * self.params.jump_compensator
            - 0.5 * volatility[:, None] ** 2
        )

        for _ in range(self.n_steps):
            z = rng.standard_normal(size=(n_options, self.n_paths))
            jump_counts = rng.poisson(jump_intensity[:, None] * dt, size=(n_options, self.n_paths))
            jump_z = rng.standard_normal(size=(n_options, self.n_paths))
            log_jump = jump_counts * self.params.mu_j + np.sqrt(jump_counts) * self.params.sigma_j * jump_z
            terminal_factor *= np.exp(drift * dt + volatility[:, None] * sqrt_dt * z + log_jump)

        bump = np.maximum(self.bump_fraction * spot, 1e-4)
        terminal = spot[:, None] * terminal_factor
        terminal_up = (spot + bump)[:, None] * terminal_factor
        terminal_down = np.maximum(spot - bump, 1e-8)[:, None] * terminal_factor

        discount = np.exp(-self.params.risk_free_rate * maturity)
        payoff = np.maximum(terminal - strike[:, None], 0.0).mean(axis=1)
        payoff_up = np.maximum(terminal_up - strike[:, None], 0.0).mean(axis=1)
        payoff_down = np.maximum(terminal_down - strike[:, None], 0.0).mean(axis=1)
        price = discount * payoff
        price_up = discount * payoff_up
        price_down = discount * payoff_down
        delta = np.clip((price_up - price_down) / (2.0 * bump), 0.0, 1.0)
        return price, price_up, price_down, delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--id-samples", type=int, default=10_000)
    parser.add_argument("--mc-paths", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=88_001)
    parser.add_argument("--risk-free-rate", type=float, default=0.02)
    parser.add_argument("--lambda-low", type=float, default=0.25)
    parser.add_argument("--lambda-high", type=float, default=1.50)
    parser.add_argument("--mu-j", type=float, default=-0.10)
    parser.add_argument("--sigma-j", type=float, default=0.25)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--xgb-model", type=Path, default=None)
    return parser.parse_args()


def prepare_merton_artifacts(
    base_results_dir: Path,
    experiment_dir: Path,
    xgb_model: Path | None,
) -> None:
    """Ensure seed checkpoints and optional XGBoost artifact live in this experiment."""

    if not any((seed_dir / "residual_approximator.pt").exists() for seed_dir in experiment_dir.glob("seed_*")):
        source = latest_multiseed_experiment(base_results_dir)
        if source is not None:
            for seed_dir in source.glob("seed_*"):
                if seed_dir.is_dir():
                    copy_artifact(seed_dir, experiment_dir / seed_dir.name)
        else:
            flat_required = ["scaler_metadata.json", "residual_approximator.pt", "vanilla_fnn.pt"]
            flat_source = legacy_dir_with_files(base_results_dir, flat_required) or latest_experiment_with_files(
                base_results_dir, flat_required
            )
            if flat_source is not None:
                for rel in flat_required:
                    copy_artifact(flat_source / rel, experiment_dir / rel)

    if xgb_model is not None and xgb_model.exists():
        copy_artifact(xgb_model, experiment_dir / "xgboost_model.json")
    elif not (experiment_dir / "xgboost_model.json").exists():
        source = (
            legacy_dir_with_files(base_results_dir, ["xgboost_model.json"])
            or latest_experiment_with_files(base_results_dir, ["xgboost_model.json"])
        )
        if source is not None:
            copy_artifact(source / "xgboost_model.json", experiment_dir / "xgboost_model.json")


def load_training_scaler(path: Path) -> StandardScaler:
    with path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(metadata["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(metadata["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


def discover_seed_dirs(results_dir: Path) -> list[tuple[int, Path]]:
    seed_dirs: list[tuple[int, Path]] = []
    for path in sorted(results_dir.glob("seed_*")):
        try:
            seed = int(path.name.split("_", 1)[1])
        except ValueError:
            continue
        required = [
            path / "residual_approximator.pt",
            path / "vanilla_fnn.pt",
            path / "scaler_metadata.json",
        ]
        if all(item.exists() for item in required):
            seed_dirs.append((seed, path))
    if seed_dirs:
        return seed_dirs
    fallback = [
        results_dir / "residual_approximator.pt",
        results_dir / "vanilla_fnn.pt",
        results_dir / "scaler_metadata.json",
    ]
    if all(item.exists() for item in fallback):
        return [(-1, results_dir)]
    raise FileNotFoundError("No seed checkpoints found. Run main.py --multi-seed first.")


def load_seed_models(seed_dir: Path, device: str) -> dict[str, torch.nn.Module]:
    residual = ResidualApproximator()
    residual.load_state_dict(torch.load(seed_dir / "residual_approximator.pt", map_location=device))
    residual.to(device)
    vanilla = VanillaFNN()
    vanilla.load_state_dict(torch.load(seed_dir / "vanilla_fnn.pt", map_location=device))
    vanilla.to(device)
    return {"ResidualApproximator": residual, "VanillaFNN": vanilla}


def scalar_metrics(
    seed: int,
    model: str,
    environment: str,
    dataset: OptionDataset,
    prediction: np.ndarray,
) -> dict[str, float | str | int]:
    error = dataset.delta - prediction
    return {
        "seed": seed,
        "model": model,
        "environment": environment,
        "mae": float(mean_absolute_error(dataset.delta, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(dataset.delta, prediction))),
        "max_error": float(np.max(np.abs(error))),
    }


def surface_frame(
    model: str,
    dataset: OptionDataset,
    jump_intensity: np.ndarray,
    prediction: np.ndarray,
    bins: int = 20,
) -> pd.DataFrame:
    spot = dataset.x[:, 0]
    strike = dataset.x[:, 1]
    frame = pd.DataFrame(
        {
            "model": model,
            "moneyness": spot / strike,
            "jump_intensity": jump_intensity,
            "abs_error": np.abs(dataset.delta - prediction),
        }
    )
    frame["moneyness_bin"] = pd.cut(frame["moneyness"], bins=bins)
    frame["jump_bin"] = pd.cut(frame["jump_intensity"], bins=bins)
    return (
        frame.groupby(["model", "moneyness_bin", "jump_bin"], observed=True)
        .agg(
            mae=("abs_error", "mean"),
            moneyness=("moneyness", "mean"),
            jump_intensity=("jump_intensity", "mean"),
        )
        .reset_index()[["model", "moneyness", "jump_intensity", "mae"]]
    )


def final_comparison_table(metrics: pd.DataFrame) -> pd.DataFrame:
    mean_metrics = (
        metrics.groupby(["model", "environment"], observed=True)["mae"]
        .mean()
        .reset_index()
        .pivot(index="model", columns="environment", values="mae")
    )
    rows = []
    for model, values in mean_metrics.iterrows():
        id_mae = float(values["ID_BlackScholes"])
        ood_mae = float(values["OOD_Merton"])
        rows.append(
            {
                "model": model,
                "id_mae": id_mae,
                "ood_mae": ood_mae,
                "absolute_increase": ood_mae - id_mae,
                "robustness_ratio": ood_mae / id_mae if id_mae > 0 else np.inf,
            }
        )
    return pd.DataFrame(rows).sort_values("absolute_increase")


def main() -> None:
    args = parse_args()
    base_results_dir = args.results_dir
    experiment_name, experiment_dir = create_experiment_dir(
        base_results_dir,
        mode="merton",
        experiment_name=args.experiment_name,
    )
    prepare_merton_artifacts(base_results_dir, experiment_dir, args.xgb_model)
    save_config(
        experiment_dir,
        {
            "experiment_name": experiment_name,
            "runtime_mode": "eval",
            "seeds_used": [seed for seed, _ in discover_seed_dirs(experiment_dir)],
            "model_types": ["VanillaFNN", "ResidualApproximator", "XGBoost"],
            "sample_sizes": {
                "id": args.id_samples,
                "ood": args.samples,
                "mc_paths": args.mc_paths,
                "steps": args.steps,
                "batch_size": args.batch_size,
            },
            "ood_regimes_used": [
                {
                    "name": "Merton",
                    "lambda_range": [args.lambda_low, args.lambda_high],
                    "mu_j": args.mu_j,
                    "sigma_j": args.sigma_j,
                }
            ],
            "risk_free_rate": args.risk_free_rate,
            "device": args.device,
        },
    )
    append_log(experiment_dir, f"created experiment {experiment_name}")
    seed_dirs = discover_seed_dirs(experiment_dir)

    bs_engine = BlackScholesEngine(risk_free_rate=args.risk_free_rate)
    id_dataset = bs_engine.generate_dataset(args.id_samples, TRAIN_REGIME, seed=args.seed)
    merton = MertonSimulator(
        params=MertonParams(
            risk_free_rate=args.risk_free_rate,
            lambda_range=(args.lambda_low, args.lambda_high),
            mu_j=args.mu_j,
            sigma_j=args.sigma_j,
        ),
        n_paths=args.mc_paths,
        n_steps=args.steps,
        n_jobs=args.n_jobs,
    )
    merton_data = merton.generate_dataset(args.samples, TRAIN_REGIME, seed=args.seed + 1)
    ood_dataset = merton_data.option_data

    rows: list[dict[str, float | str | int]] = []
    surfaces: list[pd.DataFrame] = []
    for seed, seed_dir in seed_dirs:
        scaler = load_training_scaler(seed_dir / "scaler_metadata.json")
        models = load_seed_models(seed_dir, args.device)
        for environment, dataset in (("ID_BlackScholes", id_dataset), ("OOD_Merton", ood_dataset)):
            x_scaled = transform_with_training_scaler(scaler, dataset)
            for model_name, model in models.items():
                pred = predict_torch_model(
                    model,
                    x_scaled,
                    dataset.bs_delta if model_name == "ResidualApproximator" else None,
                    batch_size=args.batch_size,
                    device=args.device,
                )
                rows.append(scalar_metrics(seed, model_name, environment, dataset, pred))
                if environment == "OOD_Merton":
                    surfaces.append(surface_frame(model_name, dataset, merton_data.jump_intensity, pred))

    xgb_path = experiment_dir / "xgboost_model.json"
    if xgb_path.exists():
        xgb = load_xgboost_model(xgb_path)
        for environment, dataset in (("ID_BlackScholes", id_dataset), ("OOD_Merton", ood_dataset)):
            xgb_features = make_xgboost_features(dataset, risk_free_rate=args.risk_free_rate)
            pred = np.asarray(xgb.predict(xgb_features), dtype=np.float32)
            rows.append(scalar_metrics(-1, "XGBoost", environment, dataset, pred))
            if environment == "OOD_Merton":
                surfaces.append(surface_frame("XGBoost", dataset, merton_data.jump_intensity, pred))

    metrics = pd.DataFrame(rows)
    surface = pd.concat(surfaces, ignore_index=True)
    comparison = final_comparison_table(metrics)
    metrics.to_csv(experiment_dir / "merton_shift_metrics.csv", index=False)
    surface.to_csv(experiment_dir / "merton_error_surface.csv", index=False)
    comparison.to_csv(experiment_dir / "final_comparison_table.csv", index=False)
    plot_id_vs_merton_comparison(metrics, experiment_dir / "merton_id_ood_comparison.png")
    plot_merton_error_heatmap(surface, experiment_dir / "merton_error_surface_heatmap.png")

    print(comparison.to_string(index=False))
    append_log(experiment_dir, "completed Merton evaluation")
    print(f"\nSaved final comparison to {experiment_dir / 'final_comparison_table.csv'}")
    print(f"Experiment folder: {experiment_dir}")


if __name__ == "__main__":
    main()
