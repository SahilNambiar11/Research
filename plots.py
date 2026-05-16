"""Visualization pipeline for shifted-regime error analysis."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.tri import Triangulation


def plot_error_surfaces(surface_df: pd.DataFrame, output_dir: Path) -> None:
    """Generate 3D MAE surfaces over moneyness and volatility."""

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    for (model, shift), subset in surface_df.groupby(["model", "shift"]):
        if subset.empty:
            continue
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        triangulation = Triangulation(subset["moneyness"], subset["volatility"])
        surface = ax.plot_trisurf(
            triangulation,
            subset["mae"],
            cmap="viridis",
            linewidth=0.15,
            antialiased=True,
        )
        ax.set_xlabel("Moneyness (S/K)")
        ax.set_ylabel("Volatility")
        ax.set_zlabel("MAE")
        ax.set_title(f"{model} - {shift}")
        fig.colorbar(surface, ax=ax, shrink=0.65, label="MAE")
        fig.tight_layout()
        fig.savefig(output_dir / f"surface_{model}_{shift}.png", dpi=160)
        plt.close(fig)


def plot_error_comparison(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    """Generate MAE bar charts comparing all models across shift regimes."""

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=metrics_df, x="shift", y="mae", hue="model", ax=ax)
    ax.set_xlabel("Shift Regime")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Error Comparison Across Distributional Shifts")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "error_comparison.png", dpi=180)
    plt.close(fig)


def plot_id_vs_merton_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Generate an ID vs Merton OOD MAE comparison bar chart."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plot_data = metrics_df[metrics_df["environment"].isin(["ID_BlackScholes", "OOD_Merton"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_data, x="model", y="mae", hue="environment", errorbar="sd", ax=ax)
    ax.set_xlabel("Model")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("ID Black-Scholes vs Merton Jump-Diffusion OOD")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_merton_error_heatmap(surface_df: pd.DataFrame, output_path: Path) -> None:
    """Generate Merton MAE heatmaps over moneyness and jump intensity."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white")
    models = list(surface_df["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(14, 5), squeeze=False)
    for ax, model in zip(axes[0], models):
        subset = surface_df[surface_df["model"] == model].copy()
        subset["moneyness_bucket"] = pd.cut(subset["moneyness"], bins=10)
        subset["jump_intensity_bucket"] = pd.cut(subset["jump_intensity"], bins=10)
        heat = subset.pivot_table(
            index="jump_intensity_bucket",
            columns="moneyness_bucket",
            values="mae",
            observed=True,
        )
        heatmap = sns.heatmap(heat, ax=ax, cmap="rocket_r", cbar=True)
        ax.set_title(model, fontsize=14)
        ax.set_xlabel("Moneyness", fontsize=12)
        ax.set_ylabel("Jump Intensity", fontsize=12)
        ax.tick_params(axis="both", labelsize=10)
        colorbar = heatmap.collections[0].colorbar
        if colorbar is not None:
            colorbar.ax.tick_params(labelsize=10)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
