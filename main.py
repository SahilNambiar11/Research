"""CLI entry point for Neural Delta Approximator robustness experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engine import BlackScholesEngine
from experiment_utils import append_log, create_experiment_dir, save_config
from evaluator import (
    TRAIN_REGIME,
    evaluate_predictions,
    make_error_surface_frame,
    predict_torch_model,
    simulate_distributional_shift,
    transform_with_training_scaler,
)
from models import ResidualApproximator, VanillaFNN, XGBoostWrapper
from stochastic_vol import HestonParams, HestonSimulator


class DeltaLoss(nn.Module):
    """MSE loss applied directly to predicted call deltas."""

    def __init__(self) -> None:
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.mse(pred, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--test-samples", type=int, default=30_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-seed", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 999])
    parser.add_argument("--risk-free-rate", type=float, default=0.02)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--plots-dir", type=Path, default=Path("plots"))
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-xgboost", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_torch_model(
    model: nn.Module,
    x_scaled: np.ndarray,
    y: np.ndarray,
    bs_delta: np.ndarray | None,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
) -> list[float]:
    """Train a vanilla or residual PyTorch delta model with DataLoader batches."""

    model.to(device)
    loss_fn = DeltaLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32)
    y_tensor = torch.as_tensor(y, dtype=torch.float32)
    if bs_delta is None:
        dataset = TensorDataset(x_tensor, y_tensor)
    else:
        bs_tensor = torch.as_tensor(bs_delta, dtype=torch.float32)
        dataset = TensorDataset(x_tensor, bs_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    losses: list[float] = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if bs_delta is None:
                x_batch, y_batch = batch
                pred = model(x_batch.to(device))
            else:
                x_batch, bs_batch, y_batch = batch
                pred = model(x_batch.to(device), bs_batch.to(device))
            y_device = y_batch.to(device)
            loss = loss_fn(pred, y_device)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * y_batch.shape[0]
            total_count += y_batch.shape[0]
        losses.append(total_loss / total_count)
    return losses


def compute_delta_metrics(
    model: str,
    environment: str,
    seed: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | str | int]:
    error = y_true - y_pred
    return {
        "seed": seed,
        "model": model,
        "environment": environment,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_error": float(np.max(np.abs(error))),
    }


def save_scaler_metadata(scaler: StandardScaler, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "fit_scope": "training_only",
                "feature_order": ["spot", "strike", "volatility", "maturity"],
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            },
            fh,
            indent=2,
        )


def summarize_multiseed(metrics_df: pd.DataFrame) -> pd.DataFrame:
    long = metrics_df.melt(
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


def run_multiseed_stability(args: argparse.Namespace) -> None:
    """Train Vanilla/Residual across fixed seeds and evaluate ID vs Heston OOD."""

    args.results_dir.mkdir(parents=True, exist_ok=True)
    engine = BlackScholesEngine(risk_free_rate=args.risk_free_rate)
    id_test = engine.generate_dataset(args.test_samples, TRAIN_REGIME, seed=20_240)
    heston = HestonSimulator(
        params=HestonParams(risk_free_rate=args.risk_free_rate),
        n_paths=2048,
        n_steps=48,
    )
    heston_test = heston.generate_dataset(args.test_samples, TRAIN_REGIME, seed=20_241).option_data

    rows: list[dict[str, float | str | int]] = []
    loss_rows: list[pd.DataFrame] = []

    for seed in args.seeds:
        set_seeds(seed)
        seed_dir = args.results_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        train = engine.generate_dataset(args.samples, TRAIN_REGIME, seed=seed)
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(train.x).astype(np.float32)
        save_scaler_metadata(scaler, seed_dir / "scaler_metadata.json")

        residual = ResidualApproximator()
        residual_losses = train_torch_model(
            residual,
            x_train_scaled,
            train.delta,
            train.bs_delta,
            args.epochs,
            args.batch_size,
            args.lr,
            args.device,
        )

        vanilla = VanillaFNN()
        vanilla_losses = train_torch_model(
            vanilla,
            x_train_scaled,
            train.delta,
            None,
            args.epochs,
            args.batch_size,
            args.lr,
            args.device,
        )

        torch.save(residual.state_dict(), seed_dir / "residual_approximator.pt")
        torch.save(vanilla.state_dict(), seed_dir / "vanilla_fnn.pt")

        loss_rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "epoch": np.arange(1, len(residual_losses) + 1),
                    "ResidualApproximator": residual_losses,
                    "VanillaFNN": vanilla_losses,
                }
            )
        )

        for environment, dataset in (
            ("ID_BlackScholes", id_test),
            ("OOD_Heston", heston_test),
        ):
            x_test_scaled = transform_with_training_scaler(scaler, dataset)
            residual_pred = predict_torch_model(
                residual,
                x_test_scaled,
                dataset.bs_delta,
                batch_size=args.batch_size,
                device=args.device,
            )
            vanilla_pred = predict_torch_model(
                vanilla,
                x_test_scaled,
                None,
                batch_size=args.batch_size,
                device=args.device,
            )
            rows.append(
                compute_delta_metrics(
                    "ResidualApproximator", environment, seed, dataset.delta, residual_pred
                )
            )
            rows.append(compute_delta_metrics("VanillaFNN", environment, seed, dataset.delta, vanilla_pred))

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(args.results_dir / "multiseed_metrics.csv", index=False)
    summarize_multiseed(metrics_df).to_csv(args.results_dir / "multiseed_summary.csv", index=False)
    pd.concat(loss_rows, ignore_index=True).to_csv(
        args.results_dir / "multiseed_training_losses.csv", index=False
    )
    print(summarize_multiseed(metrics_df).to_string(index=False))


def main() -> None:
    args = parse_args()
    set_seeds(args.seed)
    mode = "multiseed" if args.multi_seed else "train"
    experiment_name, experiment_dir = create_experiment_dir(
        args.results_dir,
        mode=mode,
        experiment_name=args.experiment_name,
    )
    args.results_dir = experiment_dir
    args.plots_dir = experiment_dir / "plots"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    save_config(
        experiment_dir,
        {
            "experiment_name": experiment_name,
            "runtime_mode": mode,
            "seeds_used": args.seeds if args.multi_seed else [args.seed],
            "model_types": ["VanillaFNN", "ResidualApproximator"]
            + ([] if args.skip_xgboost else ["XGBoost"]),
            "sample_sizes": {
                "train": args.samples,
                "test": args.test_samples,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
            },
            "ood_regimes_used": ["Heston"] if args.multi_seed else ["Black-Scholes shifts"],
            "risk_free_rate": args.risk_free_rate,
            "device": args.device,
        },
    )
    append_log(experiment_dir, f"created experiment {experiment_name}")

    if args.multi_seed:
        run_multiseed_stability(args)
        append_log(experiment_dir, "completed multiseed stability run")
        print(f"\nExperiment folder: {experiment_dir}")
        return

    engine = BlackScholesEngine(risk_free_rate=args.risk_free_rate)
    train = engine.generate_dataset(args.samples, TRAIN_REGIME, seed=args.seed)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(train.x).astype(np.float32)

    save_scaler_metadata(scaler, args.results_dir / "scaler_metadata.json")

    residual = ResidualApproximator()
    residual_losses = train_torch_model(
        residual,
        x_train_scaled,
        train.delta,
        train.bs_delta,
        args.epochs,
        args.batch_size,
        args.lr,
        args.device,
    )

    vanilla = VanillaFNN()
    vanilla_losses = train_torch_model(
        vanilla,
        x_train_scaled,
        train.delta,
        None,
        args.epochs,
        args.batch_size,
        args.lr,
        args.device,
    )

    models: dict[str, object] = {
        "ResidualApproximator": residual,
        "VanillaFNN": vanilla,
    }

    if not args.skip_xgboost:
        xgb = XGBoostWrapper()
        xgb.fit(x_train_scaled, train.delta)
        models["XGBoost"] = xgb

    shifted = simulate_distributional_shift(engine, n_samples=args.test_samples, seed=args.seed + 10_000)
    metrics: list[dict[str, float | str]] = []
    surfaces: list[pd.DataFrame] = []

    for shift_name, dataset in shifted.items():
        x_test_scaled = transform_with_training_scaler(scaler, dataset)

        residual_pred = predict_torch_model(
            residual,
            x_test_scaled,
            dataset.bs_delta,
            batch_size=args.batch_size,
            device=args.device,
        )
        metrics.append(evaluate_predictions("ResidualApproximator", shift_name, dataset, residual_pred))
        surfaces.append(
            make_error_surface_frame("ResidualApproximator", shift_name, dataset, residual_pred)
        )

        vanilla_pred = predict_torch_model(
            vanilla,
            x_test_scaled,
            None,
            batch_size=args.batch_size,
            device=args.device,
        )
        metrics.append(evaluate_predictions("VanillaFNN", shift_name, dataset, vanilla_pred))
        surfaces.append(make_error_surface_frame("VanillaFNN", shift_name, dataset, vanilla_pred))

        if "XGBoost" in models:
            xgb_pred = models["XGBoost"].predict(x_test_scaled)
            metrics.append(evaluate_predictions("XGBoost", shift_name, dataset, xgb_pred))
            surfaces.append(make_error_surface_frame("XGBoost", shift_name, dataset, xgb_pred))

    metrics_df = pd.DataFrame(metrics)
    surface_df = pd.concat(surfaces, ignore_index=True)
    metrics_df.to_csv(args.results_dir / "shift_metrics.csv", index=False)
    surface_df.to_csv(args.results_dir / "error_surfaces.csv", index=False)

    pd.DataFrame(
        {
            "epoch": np.arange(1, len(residual_losses) + 1),
            "ResidualApproximator": residual_losses,
            "VanillaFNN": vanilla_losses,
        }
    ).to_csv(args.results_dir / "training_losses.csv", index=False)

    if not args.no_plots:
        from plots import plot_error_comparison, plot_error_surfaces

        plot_error_comparison(metrics_df, args.plots_dir)
        plot_error_surfaces(surface_df, args.plots_dir)

    torch.save(residual.state_dict(), args.results_dir / "residual_approximator.pt")
    torch.save(vanilla.state_dict(), args.results_dir / "vanilla_fnn.pt")

    print(metrics_df.sort_values(["shift", "model"]).to_string(index=False))
    print(f"\nSaved metrics to {args.results_dir / 'shift_metrics.csv'}")
    print(f"Saved scaler metadata to {args.results_dir / 'scaler_metadata.json'}")
    if not args.no_plots:
        print(f"Saved plots to {args.plots_dir}")
    append_log(experiment_dir, "completed train run")
    print(f"Experiment folder: {experiment_dir}")


if __name__ == "__main__":
    main()
