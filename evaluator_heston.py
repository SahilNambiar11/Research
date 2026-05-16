"""Evaluate trained delta approximators under a Heston OOD stress test."""

from __future__ import annotations

import argparse
import json
import os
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
from stochastic_vol import HestonParams, HestonSimulator
from xgboost_baseline import load_xgboost_model, make_xgboost_features


EXPECTED_SEEDS = {42, 123, 456, 789, 999}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--id-samples", type=int, default=10_000)
    parser.add_argument("--mc-paths", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7_777)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--xgb-model", type=Path, default=None)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--theta", type=float, default=0.04)
    parser.add_argument("--xi", type=float, default=0.6)
    parser.add_argument("--rho", type=float, default=-0.65)
    parser.add_argument("--risk-free-rate", type=float, default=0.02)
    return parser.parse_args()


def latest_full_multiseed_experiment(results_dir: Path) -> Path | None:
    """Find the newest full multiseed experiment containing the expected seed folders."""

    root = results_dir / "experiments"
    if not root.exists():
        return None
    candidates = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.stat().st_mtime)

    def has_expected_seed_artifacts(path: Path) -> bool:
        seed_names = {seed_dir.name for seed_dir in path.glob("seed_*") if seed_dir.is_dir()}
        required_names = {f"seed_{seed}" for seed in EXPECTED_SEEDS}
        if not required_names.issubset(seed_names):
            return False
        return all(
            (path / f"seed_{seed}" / "residual_approximator.pt").exists()
            and (path / f"seed_{seed}" / "vanilla_fnn.pt").exists()
            and (path / f"seed_{seed}" / "scaler_metadata.json").exists()
            for seed in EXPECTED_SEEDS
        )

    def is_multiseed_experiment(path: Path) -> bool:
        if path.name.endswith("_multiseed"):
            return True
        config_path = path / "config.json"
        if not config_path.exists():
            return False
        try:
            with config_path.open("r", encoding="utf-8") as fh:
                config = json.load(fh)
        except json.JSONDecodeError:
            return False
        return config.get("runtime_mode") == "multiseed"

    for path in reversed(candidates):
        if is_multiseed_experiment(path) and has_expected_seed_artifacts(path):
            return path

    for path in reversed(candidates):
        if has_expected_seed_artifacts(path):
            return path
    return None


def prepare_heston_artifacts(
    base_results_dir: Path,
    experiment_dir: Path,
    xgb_model: Path | None,
) -> None:
    """Ensure seed checkpoints and optional XGBoost artifact live in this experiment."""

    if not any((seed_dir / "residual_approximator.pt").exists() for seed_dir in experiment_dir.glob("seed_*")):
        source = latest_full_multiseed_experiment(base_results_dir) or latest_multiseed_experiment(base_results_dir)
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
    """Recreate the training-only StandardScaler from saved metadata."""

    with path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(metadata["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(metadata["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


def discover_seed_dirs(results_dir: Path) -> list[tuple[int, Path]]:
    """Find seed checkpoint folders, falling back to legacy flat checkpoints."""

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
    """Load one seed's frozen PyTorch checkpoints without retraining."""

    residual = ResidualApproximator()
    residual.load_state_dict(
        torch.load(seed_dir / "residual_approximator.pt", map_location=device)
    )
    residual.to(device)

    vanilla = VanillaFNN()
    vanilla.load_state_dict(torch.load(seed_dir / "vanilla_fnn.pt", map_location=device))
    vanilla.to(device)
    return {
        "ResidualApproximator": residual,
        "VanillaFNN": vanilla,
    }


def load_optional_xgboost(path: Path) -> Any | None:
    """Load the saved XGBoost artifact for inference without retraining."""

    if not path.exists():
        print(f"XGBoost artifact not found at {path}; skipping XGBoost without retraining.")
        return None
    return load_xgboost_model(path)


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


def bucket_metrics(
    model: str,
    environment: str,
    dataset: OptionDataset,
    prediction: np.ndarray,
) -> pd.DataFrame:
    """Compute MAE/RMSE/max error by moneyness, maturity, and vol buckets."""

    frame = base_error_frame(model, environment, dataset, prediction)
    bucket_defs = {
        "moneyness": pd.cut(frame["moneyness"], bins=[0.0, 0.8, 0.95, 1.05, 1.2, np.inf]),
        "maturity": pd.cut(frame["maturity"], bins=[0.0, 0.25, 0.5, 0.75, np.inf]),
        "volatility": pd.cut(frame["volatility"], bins=[0.0, 0.15, 0.25, 0.35, np.inf]),
    }
    rows: list[pd.DataFrame] = []
    for bucket_name, buckets in bucket_defs.items():
        work = frame.copy()
        work["bucket_type"] = bucket_name
        work["bucket"] = buckets.astype(str)
        rows.append(
            work.groupby(["model", "environment", "bucket_type", "bucket"], observed=True)
            .agg(
                mae=("abs_error", "mean"),
                rmse=("squared_error", lambda x: float(np.sqrt(np.mean(x)))),
                max_error=("abs_error", "max"),
                n=("abs_error", "size"),
            )
            .reset_index()
        )
    return pd.concat(rows, ignore_index=True)


def base_error_frame(
    model: str,
    environment: str,
    dataset: OptionDataset,
    prediction: np.ndarray,
) -> pd.DataFrame:
    spot = dataset.x[:, 0]
    strike = dataset.x[:, 1]
    volatility = dataset.x[:, 2]
    maturity = dataset.x[:, 3]
    error = dataset.delta - prediction
    return pd.DataFrame(
        {
            "model": model,
            "environment": environment,
            "moneyness": spot / strike,
            "volatility": volatility,
            "maturity": maturity,
            "abs_error": np.abs(error),
            "squared_error": error**2,
        }
    )


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate seed-level metrics into mean/std rows."""

    long = metrics.melt(
        id_vars=["seed", "model", "environment"],
        value_vars=["mae", "rmse", "max_error"],
        var_name="metric",
        value_name="value",
    )
    return (
        long.groupby(["model", "environment", "metric"], observed=True)["value"]
        .agg(metric_mean="mean", metric_std="std")
        .reset_index()
    )


def final_comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Summarize degradation using aggregated mean MAE values."""

    mae_summary = summary[summary["metric"] == "mae"]
    mean_metrics = (
        mae_summary.pivot(index="model", columns="environment", values="metric_mean")
    )
    rows: list[dict[str, float | str]] = []
    for model, values in mean_metrics.iterrows():
        id_mae = float(values["ID_BlackScholes"])
        ood_mae = float(values["OOD_Heston"])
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


def heston_surface_frame(
    model: str,
    dataset: OptionDataset,
    prediction: np.ndarray,
    bins: int = 20,
) -> pd.DataFrame:
    frame = base_error_frame(model, "OOD_Heston", dataset, prediction)
    frame["moneyness_bin"] = pd.cut(frame["moneyness"], bins=bins)
    frame["volatility_bin"] = pd.cut(frame["volatility"], bins=bins)
    return (
        frame.groupby(["model", "moneyness_bin", "volatility_bin"], observed=True)
        .agg(
            mae=("abs_error", "mean"),
            moneyness=("moneyness", "mean"),
            volatility=("volatility", "mean"),
        )
        .reset_index()[["model", "moneyness", "volatility", "mae"]]
    )


def plot_id_ood_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    plot_data = metrics[metrics["environment"].isin(["ID_BlackScholes", "OOD_Heston"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_data, x="model", y="mae", hue="environment", ax=ax)
    ax.set_title("Model Performance: ID Black-Scholes vs OOD Heston")
    ax.set_xlabel("Model")
    ax.set_ylabel("MAE")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_degradation(metrics: pd.DataFrame, output_path: Path) -> None:
    ratios = metrics.copy()
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=ratios, x="model", y="robustness_ratio", ax=ax, color="#4C72B0")
    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title("Heston Error Degradation: OOD MAE / ID MAE")
    ax.set_xlabel("Model")
    ax.set_ylabel("Robustness Ratio")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_heston_heatmap(surface: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="white")
    models = surface["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(14, 5), squeeze=False)
    for ax, model in zip(axes[0], models):
        subset = surface[surface["model"] == model].copy()
        subset["moneyness_bucket"] = pd.cut(subset["moneyness"], bins=10)
        subset["volatility_bucket"] = pd.cut(subset["volatility"], bins=10)
        heat = subset.pivot_table(
            index="volatility_bucket",
            columns="moneyness_bucket",
            values="mae",
            observed=True,
        )
        heatmap = sns.heatmap(heat, ax=ax, cmap="mako", cbar=True)
        ax.set_title(model, fontsize=14)
        ax.set_xlabel("Moneyness", fontsize=12)
        ax.set_ylabel("Volatility", fontsize=12)
        ax.tick_params(axis="both", labelsize=10)
        colorbar = heatmap.collections[0].colorbar
        if colorbar is not None:
            colorbar.ax.tick_params(labelsize=10)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    base_results_dir = args.results_dir
    experiment_name, experiment_dir = create_experiment_dir(
        base_results_dir,
        mode="heston",
        experiment_name=args.experiment_name,
    )
    prepare_heston_artifacts(base_results_dir, experiment_dir, args.xgb_model)
    seed_dirs = discover_seed_dirs(experiment_dir)
    save_config(
        experiment_dir,
        {
            "experiment_name": experiment_name,
            "runtime_mode": "eval",
            "seeds_used": [seed for seed, _ in seed_dirs],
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
                    "name": "Heston",
                    "kappa": args.kappa,
                    "theta": args.theta,
                    "xi": args.xi,
                    "rho": args.rho,
                }
            ],
            "risk_free_rate": args.risk_free_rate,
            "device": args.device,
        },
    )
    append_log(experiment_dir, f"created experiment {experiment_name}")

    bs_engine = BlackScholesEngine(risk_free_rate=args.risk_free_rate)
    id_dataset = bs_engine.generate_dataset(args.id_samples, TRAIN_REGIME, seed=args.seed)

    heston = HestonSimulator(
        params=HestonParams(
            kappa=args.kappa,
            theta=args.theta,
            xi=args.xi,
            rho=args.rho,
            risk_free_rate=args.risk_free_rate,
        ),
        n_paths=args.mc_paths,
        n_steps=args.steps,
    )
    ood_dataset = heston.generate_dataset(args.samples, TRAIN_REGIME, seed=args.seed + 1).option_data

    all_metrics: list[dict[str, float | str | int]] = []
    all_buckets: list[pd.DataFrame] = []
    all_surfaces: list[pd.DataFrame] = []

    for seed, seed_dir in seed_dirs:
        scaler = load_training_scaler(seed_dir / "scaler_metadata.json")
        models = load_seed_models(seed_dir, args.device)
        for environment, dataset in (("ID_BlackScholes", id_dataset), ("OOD_Heston", ood_dataset)):
            x_scaled = transform_with_training_scaler(scaler, dataset)
            for model_name, model in models.items():
                pred = predict_torch_model(
                    model,
                    x_scaled,
                    dataset.bs_delta if model_name == "ResidualApproximator" else None,
                    batch_size=args.batch_size,
                    device=args.device,
                )
                all_metrics.append(scalar_metrics(seed, model_name, environment, dataset, pred))
                all_buckets.append(bucket_metrics(model_name, environment, dataset, pred))
                if environment == "OOD_Heston":
                    all_surfaces.append(heston_surface_frame(model_name, dataset, pred))

    xgb_path = experiment_dir / "xgboost_model.json"
    xgb_model = load_optional_xgboost(xgb_path)
    if xgb_model is not None:
        for environment, dataset in (("ID_BlackScholes", id_dataset), ("OOD_Heston", ood_dataset)):
            xgb_features = make_xgboost_features(dataset, risk_free_rate=args.risk_free_rate)
            pred = np.asarray(xgb_model.predict(xgb_features), dtype=np.float32)
            all_metrics.append(scalar_metrics(-1, "XGBoost", environment, dataset, pred))
            all_buckets.append(bucket_metrics("XGBoost", environment, dataset, pred))
            if environment == "OOD_Heston":
                all_surfaces.append(heston_surface_frame("XGBoost", dataset, pred))

    metrics = pd.DataFrame(all_metrics)
    summary = summarize_metrics(metrics)
    comparison = final_comparison_table(summary)
    bucketed = pd.concat(all_buckets, ignore_index=True)
    surface = pd.concat(all_surfaces, ignore_index=True)

    metrics.to_csv(experiment_dir / "heston_shift_metrics.csv", index=False)
    summary.to_csv(experiment_dir / "heston_summary.csv", index=False)
    comparison.to_csv(experiment_dir / "final_comparison_table.csv", index=False)
    bucketed.to_csv(experiment_dir / "heston_bucket_metrics.csv", index=False)
    surface.to_csv(experiment_dir / "heston_error_surface.csv", index=False)

    plot_id_ood_comparison(metrics, experiment_dir / "ood_comparison_plot.png")
    plot_degradation(comparison, experiment_dir / "heston_error_degradation.png")
    plot_heston_heatmap(surface, experiment_dir / "error_surface_heston.png")

    print(summary.sort_values(["model", "environment", "metric"]).to_string(index=False))
    print("\nAbsolute MAE degradation:")
    print(comparison.to_string(index=False))
    append_log(experiment_dir, "completed Heston evaluation")
    print(f"\nSaved Heston metrics to {experiment_dir / 'heston_shift_metrics.csv'}")
    print(f"Saved Heston summary to {experiment_dir / 'heston_summary.csv'}")
    print(f"Saved ID/OOD plot to {experiment_dir / 'ood_comparison_plot.png'}")
    print(f"Saved Heston heatmap to {experiment_dir / 'error_surface_heston.png'}")
    print(f"Experiment folder: {experiment_dir}")


if __name__ == "__main__":
    main()
