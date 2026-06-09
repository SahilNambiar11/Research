# Neural Delta Approximator Research

This repository contains a quantitative finance research framework for learning and stress-testing European call option delta approximations. It compares analytical Black-Scholes deltas with neural network and XGBoost models under in-distribution Black-Scholes data and out-of-distribution Heston stochastic-volatility and Merton jump-diffusion regimes.

The project also includes dynamic delta-hedging backtests that translate prediction error into economic risk metrics such as hedging error, tail loss, and worst observed loss.

## Project Overview

The core research question is whether machine learning models can approximate option deltas reliably under distribution shift, and whether a neural model anchored to an analytical Black-Scholes prior is more stable than a fully data-driven model.

The repository implements:

- Vectorized Black-Scholes pricing and delta generation.
- PyTorch neural delta approximators.
- A residual neural architecture that learns corrections to Black-Scholes delta.
- XGBoost regression baseline.
- Heston stochastic-volatility Monte Carlo simulator.
- Merton jump-diffusion Monte Carlo simulator.
- Multi-seed robustness evaluation.
- Dynamic delta-hedging backtests.
- Experiment tracking with saved configs, logs, checkpoints, CSV metrics, and plots.

## Models

### Black-Scholes Baseline

Analytical European call delta:

```text
Delta = N(d1)
```

This serves as both a benchmark and as an input to the residual neural model.

### VanillaFNN

A feed-forward PyTorch neural network that maps standardized option features directly to delta:

```text
[spot, strike, volatility, maturity] -> delta
```

Architecture:

- Linear 4 -> 64
- ReLU
- Linear 64 -> 128
- ReLU
- Linear 128 -> 64
- ReLU
- Linear 64 -> 1
- Sigmoid

### ResidualApproximator

A hybrid neural model that receives standardized option features plus analytical Black-Scholes delta and learns a residual correction:

```text
predicted_delta = black_scholes_delta + epsilon_theta(features, black_scholes_delta)
```

This tests whether an analytical pricing prior improves robustness under market-model shift.

### XGBoost

An XGBoost regression baseline trained on Black-Scholes synthetic data.

Default configuration:

- `n_estimators=400`
- `max_depth=5`
- `learning_rate=0.04`
- `subsample=0.9`
- `colsample_bytree=0.9`
- `objective=reg:squarederror`
- `tree_method=hist`

## Repository Structure

```text
.
├── main.py                 # CLI for neural training and multi-seed evaluation
├── engine.py               # Vectorized Black-Scholes engine and data generator
├── models.py               # PyTorch models and XGBoost wrapper
├── stochastic_vol.py       # Heston stochastic-volatility simulator
├── evaluator.py            # Distribution-shift evaluation utilities
├── evaluator_heston.py     # Heston OOD evaluation pipeline
├── evaluator_merton.py     # Merton OOD evaluation pipeline
├── backtest_engine.py      # Dynamic delta-hedging backtests
├── train_xgboost.py        # XGBoost training entry point
├── xgboost_baseline.py     # XGBoost feature and loading helpers
├── experiment_utils.py     # Experiment folder, config, and artifact utilities
├── plots.py                # Plotting utilities
├── requirements.txt        # Python dependencies
└── results/                # Saved models, metrics, configs, logs, and plots
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Train Neural Models

Train the residual and vanilla neural models on Black-Scholes synthetic data:

```bash
python main.py
```

Default settings:

- `100,000` training samples
- `30,000` test samples
- `20` epochs
- Batch size `4,096`
- Risk-free rate `0.02`

### Run Multi-Seed Stability Evaluation

```bash
python main.py --multi-seed
```

Default seeds:

```text
42, 123, 456, 789, 999
```

This saves per-seed checkpoints, scaler metadata, training losses, and aggregate metrics under `results/experiments/`.

### Train XGBoost Baseline

```bash
python train_xgboost.py
```

This trains and saves an XGBoost model artifact for later OOD evaluation and hedging backtests.

### Evaluate Heston OOD Robustness

```bash
python evaluator_heston.py
```

Default Heston parameters:

- `kappa=2.0`
- `theta=0.04`
- `xi=0.6`
- `rho=-0.65`
- `4,096` Monte Carlo paths
- `64` time steps
- `10,000` ID samples
- `10,000` OOD samples

### Evaluate Merton OOD Robustness

```bash
python evaluator_merton.py
```

Default Merton parameters:

- Jump intensity range: `[0.25, 1.50]`
- Mean jump size: `-0.10`
- Jump volatility: `0.25`
- `4,096` Monte Carlo paths
- `64` time steps
- `10,000` ID samples
- `10,000` OOD samples

### Run Dynamic Hedging Backtests

Black-Scholes:

```bash
python backtest_engine.py --regime black_scholes
```

Heston:

```bash
python backtest_engine.py --regime heston
```

Merton:

```bash
python backtest_engine.py --regime merton
```

Default hedging setup:

- `1,000` simulated paths
- `60` trading days
- Daily rebalancing
- Models evaluated: Black-Scholes, ResidualApproximator, VanillaFNN, XGBoost

## Saved Results

The repository includes saved experiment outputs in `results/experiments/`.

### Multi-Seed Training

The multi-seed run used:

- `100,000` training samples
- `30,000` test samples
- `20` epochs
- Five random seeds: `42, 123, 456, 789, 999`

Representative in-distribution Black-Scholes MAE:

| Model | ID MAE |
| --- | ---: |
| ResidualApproximator | `0.00074` |
| VanillaFNN | `0.00567` |
| XGBoost | `0.01720` |

The residual model achieved roughly:

- `87%` lower ID MAE than VanillaFNN.
- `96%` lower ID MAE than XGBoost.

### Heston OOD Evaluation

Saved Heston evaluation settings:

- `10,000` ID Black-Scholes samples
- `10,000` OOD Heston samples
- `4,096` Monte Carlo paths
- `64` time steps

Representative MAE:

| Model | ID MAE | Heston OOD MAE |
| --- | ---: | ---: |
| ResidualApproximator | `0.00074` | `0.05148` |
| VanillaFNN | `0.00572` | `0.05143` |
| XGBoost | `0.01720` | `0.05525` |

### Merton OOD Evaluation

Saved Merton evaluation settings:

- `10,000` ID Black-Scholes samples
- `10,000` OOD Merton samples
- `4,096` Monte Carlo paths
- `64` time steps

Representative MAE:

| Model | ID MAE | Merton OOD MAE |
| --- | ---: | ---: |
| ResidualApproximator | `0.00074` | `0.04889` |
| VanillaFNN | `0.00573` | `0.04839` |
| XGBoost | `0.01738` | `0.05233` |

### Hedging Backtests

Saved hedging runs used:

- `1,000` simulated paths
- `60` trading days
- Daily rebalancing

Mean absolute hedging error:

| Regime | Black-Scholes | ResidualApproximator | VanillaFNN | XGBoost |
| --- | ---: | ---: | ---: | ---: |
| Black-Scholes | `0.1997` | `0.2014` | `0.3493` | `0.5922` |
| Heston | `0.6744` | `0.6752` | `0.7480` | `0.8257` |
| Merton | `1.1580` | `1.1590` | `1.2640` | `1.5193` |

The residual model improved mean absolute hedging error by approximately:

- `42%` vs VanillaFNN in the Black-Scholes hedging regime.
- `10%` vs VanillaFNN in the Heston hedging regime.
- `24%` vs XGBoost in the Merton hedging regime.

## Experiment Artifacts

Each experiment folder may include:

- `config.json` for reproducibility settings.
- `run.log` for execution timestamps.
- `.pt` PyTorch model checkpoints.
- `xgboost_model.json` model artifact.
- `scaler_metadata.json` containing training-only scaler state.
- CSV metrics for per-seed and aggregate evaluation.
- PNG plots for comparison charts, error surfaces, tail risk, and hedging distributions.

## Notes

- Feature order for neural models is `[spot, strike, volatility, maturity]`.
- Feature order for XGBoost is `[spot, strike, maturity, risk_free_rate, volatility]`.
- Standardization is fit only on training data and then reused for validation, OOD, and hedging evaluation.
- Heston and Merton OOD deltas are estimated by finite differences using Monte Carlo simulations.
