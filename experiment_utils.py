"""Experiment folder utilities for reproducible, isolated runs."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


def make_experiment_name(mode: str) -> str:
    """Return a timestamped experiment name such as 2026-05-10_15-32-11_multiseed."""

    return f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{mode}"


def experiments_root(results_dir: Path) -> Path:
    """Return the canonical experiments root under a base results directory."""

    return results_dir / "experiments"


def create_experiment_dir(
    results_dir: Path,
    mode: str,
    experiment_name: str | None,
) -> tuple[str, Path]:
    """Create and return the experiment name and directory."""

    name = experiment_name or make_experiment_name(mode)
    path = experiments_root(results_dir) / name
    path.mkdir(parents=True, exist_ok=True)
    return name, path


def save_config(experiment_dir: Path, config: dict[str, Any]) -> None:
    """Write a reproducibility config file for an experiment."""

    with (experiment_dir / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2, default=str)


def append_log(experiment_dir: Path, message: str) -> None:
    """Append a short line to the experiment log."""

    with (experiment_dir / "run.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")


def copy_artifact(src: Path, dst: Path) -> None:
    """Copy one file or directory into an experiment folder."""

    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def latest_experiment_with_files(
    results_dir: Path,
    required_relative_paths: list[str],
) -> Path | None:
    """Find the newest experiment containing all required relative file paths."""

    root = experiments_root(results_dir)
    if not root.exists():
        return None
    candidates = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for path in reversed(candidates):
        if all((path / rel).exists() for rel in required_relative_paths):
            return path
    return None


def latest_multiseed_experiment(results_dir: Path) -> Path | None:
    """Find the newest experiment containing saved seed model directories."""

    root = experiments_root(results_dir)
    if not root.exists():
        return None
    candidates = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for path in reversed(candidates):
        if any((seed_dir / "residual_approximator.pt").exists() for seed_dir in path.glob("seed_*")):
            return path
    return None


def legacy_dir_with_files(results_dir: Path, required_relative_paths: list[str]) -> Path | None:
    """Return the old flat results directory if it contains required files."""

    if all((results_dir / rel).exists() for rel in required_relative_paths):
        return results_dir
    return None
