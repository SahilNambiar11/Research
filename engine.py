"""Vectorized Black-Scholes analytical engine and synthetic data generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple

import numpy as np
from scipy.special import ndtr


Range = tuple[float, float]


class OptionDataset(NamedTuple):
    """Container for generated option samples."""

    x: np.ndarray
    delta: np.ndarray
    price: np.ndarray
    bs_delta: np.ndarray


@dataclass(frozen=True)
class BlackScholesEngine:
    """Vectorized Black-Scholes engine for European call options.

    The call delta is N(d1), where:
        d1 = [ln(S / K) + (r + 0.5 * sigma^2) * T] / [sigma * sqrt(T)]

    Inputs are broadcast through NumPy arrays, so callers can pass scalars,
    vectors, or compatible higher-dimensional arrays.
    """

    risk_free_rate: float = 0.02

    @staticmethod
    def _as_array(value: np.ndarray | float) -> np.ndarray:
        return np.asarray(value, dtype=np.float64)

    def _d1(
        self,
        spot: np.ndarray | float,
        strike: np.ndarray | float,
        volatility: np.ndarray | float,
        maturity: np.ndarray | float,
    ) -> np.ndarray:
        spot_arr = np.maximum(self._as_array(spot), 1e-12)
        strike_arr = np.maximum(self._as_array(strike), 1e-12)
        vol_arr = np.maximum(self._as_array(volatility), 1e-12)
        mat_arr = np.maximum(self._as_array(maturity), 1e-12)
        numerator = np.log(spot_arr / strike_arr) + (
            self.risk_free_rate + 0.5 * vol_arr**2
        ) * mat_arr
        denominator = vol_arr * np.sqrt(mat_arr)
        return numerator / denominator

    def _d2(
        self,
        spot: np.ndarray | float,
        strike: np.ndarray | float,
        volatility: np.ndarray | float,
        maturity: np.ndarray | float,
    ) -> np.ndarray:
        vol_arr = np.maximum(self._as_array(volatility), 1e-12)
        mat_arr = np.maximum(self._as_array(maturity), 1e-12)
        return self._d1(spot, strike, volatility, maturity) - vol_arr * np.sqrt(mat_arr)

    def calc_price(
        self,
        spot: np.ndarray | float,
        strike: np.ndarray | float,
        volatility: np.ndarray | float,
        maturity: np.ndarray | float,
    ) -> np.ndarray:
        """Return vectorized Black-Scholes European call prices."""

        spot_arr = self._as_array(spot)
        strike_arr = self._as_array(strike)
        mat_arr = np.maximum(self._as_array(maturity), 1e-12)
        d1 = self._d1(spot_arr, strike_arr, volatility, mat_arr)
        d2 = self._d2(spot_arr, strike_arr, volatility, mat_arr)
        discount = np.exp(-self.risk_free_rate * mat_arr)
        return spot_arr * ndtr(d1) - strike_arr * discount * ndtr(d2)

    def calc_delta(
        self,
        spot: np.ndarray | float,
        strike: np.ndarray | float,
        volatility: np.ndarray | float,
        maturity: np.ndarray | float,
    ) -> np.ndarray:
        """Return vectorized Black-Scholes European call deltas."""

        return ndtr(self._d1(spot, strike, volatility, maturity))

    def generate_dataset(
        self,
        n_samples: int,
        regimes: Mapping[str, Range | tuple[Range, ...]] | None = None,
        seed: int | None = None,
    ) -> OptionDataset:
        """Generate synthetic call-option samples under configurable regimes.

        Expected feature order is ``[spot, strike, volatility, maturity]``.
        Supported regime keys are ``spot``, ``strike``, ``volatility``,
        ``maturity``, and optional ``moneyness``. If ``moneyness`` is supplied,
        spot is generated as ``strike * moneyness`` so that explicit S/K shift
        regimes can be constructed without rejection sampling.
        """

        cfg: dict[str, Range | tuple[Range, ...]] = {
            "spot": (60.0, 140.0),
            "strike": (80.0, 120.0),
            "volatility": (0.1, 0.3),
            "maturity": (0.1, 1.0),
        }
        if regimes:
            cfg.update(regimes)

        rng = np.random.default_rng(seed)
        strike = self._sample_ranges(rng, n_samples, cfg["strike"])
        volatility = self._sample_ranges(rng, n_samples, cfg["volatility"])
        maturity = self._sample_ranges(rng, n_samples, cfg["maturity"])

        if "moneyness" in cfg:
            moneyness = self._sample_ranges(rng, n_samples, cfg["moneyness"])
            spot = strike * moneyness
        else:
            spot = self._sample_ranges(rng, n_samples, cfg["spot"])

        delta = self.calc_delta(spot, strike, volatility, maturity)
        price = self.calc_price(spot, strike, volatility, maturity)
        x = np.column_stack((spot, strike, volatility, maturity)).astype(np.float32)
        y = delta.astype(np.float32)
        return OptionDataset(x=x, delta=y, price=price.astype(np.float32), bs_delta=y.copy())

    @staticmethod
    def _sample_ranges(
        rng: np.random.Generator,
        n_samples: int,
        ranges: Range | tuple[Range, ...],
    ) -> np.ndarray:
        if isinstance(ranges[0], tuple):
            choices = rng.integers(0, len(ranges), size=n_samples)
            out = np.empty(n_samples, dtype=np.float64)
            for idx, value_range in enumerate(ranges):
                mask = choices == idx
                out[mask] = rng.uniform(value_range[0], value_range[1], size=mask.sum())
            return out
        low, high = ranges
        return rng.uniform(low, high, size=n_samples)
