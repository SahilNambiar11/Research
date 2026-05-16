"""Train and save the XGBoost Black-Scholes delta baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine import BlackScholesEngine
from experiment_utils import append_log, create_experiment_dir, save_config
from evaluator import TRAIN_REGIME
from xgboost_baseline import build_xgboost_regressor, make_xgboost_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--risk-free-rate", type=float, default=0.02)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_name, experiment_dir = create_experiment_dir(
        args.results_dir,
        mode="xgboost",
        experiment_name=args.experiment_name,
    )
    model_path = args.model_path or experiment_dir / "xgboost_model.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_config(
        experiment_dir,
        {
            "experiment_name": experiment_name,
            "runtime_mode": "train",
            "seeds_used": [args.seed],
            "model_types": ["XGBoost"],
            "sample_sizes": {"train": args.samples},
            "ood_regimes_used": [],
            "risk_free_rate": args.risk_free_rate,
        },
    )

    engine = BlackScholesEngine(risk_free_rate=args.risk_free_rate)
    train = engine.generate_dataset(
        n_samples=args.samples,
        regimes=TRAIN_REGIME,
        seed=args.seed,
    )
    x_train = make_xgboost_features(train, risk_free_rate=args.risk_free_rate)

    model = build_xgboost_regressor(seed=args.seed)
    model.fit(x_train, train.delta)
    model.save_model(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Expected XGBoost model artifact was not created: {model_path}")

    print(f"Saved XGBoost model to {model_path}")
    print("Feature order: [S, K, T, r, sigma]")
    append_log(experiment_dir, "completed XGBoost baseline training")
    print(f"Experiment folder: {experiment_dir}")


if __name__ == "__main__":
    main()
