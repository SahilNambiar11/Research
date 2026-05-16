"""Heston stochastic-volatility simulator for OOD delta stress testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from engine import BlackScholesEngine, OptionDataset


Range = tuple[float, float]


class HestonDataset(NamedTuple):
    """Container for Heston finite-difference delta samples."""

    option_data: OptionDataset
    heston_price: np.ndarray
    heston_price_up: np.ndarray
    heston_price_down: np.ndarray


@dataclass(frozen=True)
class HestonParams:
    """Parameters for risk-neutral Heston stochastic volatility dynamics."""

    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.6
    rho: float = -0.65
    risk_free_rate: float = 0.02


@dataclass(frozen=True)
class HestonSimulator:
    """Monte Carlo Heston simulator with common-random-number delta bumps.

    Asset paths follow:

        dS_t = r S_t dt + sqrt(v_t) S_t dW_1
        dv_t = kappa(theta - v_t)dt + xi sqrt(v_t)dW_2

    with corr(dW_1, dW_2) = rho. Variance is evolved with full truncation:
    negative simulated variance is floored at zero for diffusion and payoff
    propagation. Delta is estimated by finite difference:

        Delta ~= [C(S + bump) - C(S - bump)] / [2 * bump]

    The up/down simulations use the same volatility paths and Brownian shocks,
    reducing Monte Carlo noise in the estimated OOD ground-truth delta.
    """

    params: HestonParams = HestonParams()
    n_paths: int = 4096
    n_steps: int = 64
    bump_fraction: float = 0.01
    chunk_size: int = 256

    def generate_dataset(
        self,
        n_samples: int,
        regimes: dict[str, Range] | None = None,
        seed: int | None = None,
    ) -> HestonDataset:
        """Generate OOD samples with Heston finite-difference deltas.

        Feature order matches the Black-Scholes pipeline:
        ``[spot, strike, volatility, maturity]``. The volatility feature is the
        initial instantaneous volatility ``sqrt(v0)`` supplied to Heston.
        """

        cfg: dict[str, Range] = {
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
        initial_variance = volatility**2

        price, price_up, price_down, delta = self._finite_difference_delta(
            rng=rng,
            spot=spot,
            strike=strike,
            initial_variance=initial_variance,
            maturity=maturity,
        )

        bs_engine = BlackScholesEngine(risk_free_rate=self.params.risk_free_rate)
        bs_delta = bs_engine.calc_delta(spot, strike, volatility, maturity)
        x = np.column_stack((spot, strike, volatility, maturity)).astype(np.float32)
        option_data = OptionDataset(
            x=x,
            delta=delta.astype(np.float32),
            price=price.astype(np.float32),
            bs_delta=bs_delta.astype(np.float32),
        )
        return HestonDataset(
            option_data=option_data,
            heston_price=price.astype(np.float32),
            heston_price_up=price_up.astype(np.float32),
            heston_price_down=price_down.astype(np.float32),
        )

    def _finite_difference_delta(
        self,
        rng: np.random.Generator,
        spot: np.ndarray,
        strike: np.ndarray,
        initial_variance: np.ndarray,
        maturity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_samples = spot.shape[0]
        price = np.empty(n_samples, dtype=np.float64)
        price_up = np.empty(n_samples, dtype=np.float64)
        price_down = np.empty(n_samples, dtype=np.float64)
        delta = np.empty(n_samples, dtype=np.float64)

        for start in range(0, n_samples, self.chunk_size):
            end = min(start + self.chunk_size, n_samples)
            chunk = slice(start, end)
            factor = self._terminal_return_factor(
                rng=rng,
                initial_variance=initial_variance[chunk],
                maturity=maturity[chunk],
            )

            spot_chunk = spot[chunk, None]
            strike_chunk = strike[chunk, None]
            maturity_chunk = maturity[chunk]
            bump = np.maximum(self.bump_fraction * spot[chunk], 1e-4)

            terminal = spot_chunk * factor
            terminal_up = (spot[chunk] + bump)[:, None] * factor
            terminal_down = np.maximum(spot[chunk] - bump, 1e-8)[:, None] * factor

            discount = np.exp(-self.params.risk_free_rate * maturity_chunk)
            payoff = np.maximum(terminal - strike_chunk, 0.0).mean(axis=1)
            payoff_up = np.maximum(terminal_up - strike_chunk, 0.0).mean(axis=1)
            payoff_down = np.maximum(terminal_down - strike_chunk, 0.0).mean(axis=1)

            price[chunk] = discount * payoff
            price_up[chunk] = discount * payoff_up
            price_down[chunk] = discount * payoff_down
            delta[chunk] = (price_up[chunk] - price_down[chunk]) / (2.0 * bump)

        return price, price_up, price_down, np.clip(delta, 0.0, 1.0)

    def _terminal_return_factor(
        self,
        rng: np.random.Generator,
        initial_variance: np.ndarray,
        maturity: np.ndarray,
    ) -> np.ndarray:
        n_options = initial_variance.shape[0]
        variance = np.broadcast_to(initial_variance[:, None], (n_options, self.n_paths)).copy()
        factor = np.ones((n_options, self.n_paths), dtype=np.float64)
        dt = maturity[:, None] / self.n_steps
        sqrt_dt = np.sqrt(dt)
        rho_scale = np.sqrt(max(1.0 - self.params.rho**2, 0.0))

        for _ in range(self.n_steps):
            z1 = rng.standard_normal(size=(n_options, self.n_paths))
            z2 = rng.standard_normal(size=(n_options, self.n_paths))
            z_var = self.params.rho * z1 + rho_scale * z2
            variance_pos = np.maximum(variance, 0.0)
            sqrt_variance = np.sqrt(variance_pos)

            factor *= np.maximum(
                1.0 + self.params.risk_free_rate * dt + sqrt_variance * sqrt_dt * z1,
                1e-12,
            )
            variance = (
                variance
                + self.params.kappa * (self.params.theta - variance_pos) * dt
                + self.params.xi * sqrt_variance * sqrt_dt * z_var
            )

        return factor
