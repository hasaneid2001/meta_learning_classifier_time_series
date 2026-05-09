"""
synthetic_generator.py — Generate synthetic time-series with controllable
properties designed to cover the full spectrum of algorithm-favorable conditions.

Design philosophy:
  Each generated series is seeded to make one forecasting algorithm likely to win:
  - ARIMA-favorable:   stationary, short-memory autocorrelation, low noise
  - LR-favorable:      strong linear trend, low seasonality, low noise
  - RF-favorable:      non-linear, high-variance, complex structure
  - Mixed:             random combinations for diversity
"""

import numpy as np
from src.utils import logger
from src import config


RNG = np.random.default_rng(config.RANDOM_STATE)


# ── Component builders ────────────────────────────────────────────────────────

def _trend(n, slope, kind):
    t = np.linspace(0, 1, n)
    if kind == "linear":      return slope * t * n * 0.1
    if kind == "exponential": return slope * (np.exp(3 * t) - 1)
    if kind == "quadratic":   return slope * (t ** 2) * n * 0.05
    return np.zeros(n)


def _seasonal(n, period, amplitude):
    if period < 2:
        return np.zeros(n)
    t = np.arange(n)
    return amplitude * np.sin(2 * np.pi * t / period)


def _ar1(n, phi, sigma, rng):
    """AR(1) process: x_t = phi*x_{t-1} + eps."""
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, sigma)
    return x


# ── Profile generators ────────────────────────────────────────────────────────

def _arima_favorable(n, rng) -> np.ndarray:
    """Stationary AR(1) with moderate autocorrelation — ARIMA tends to win."""
    phi   = rng.uniform(0.5, 0.85)
    sigma = rng.uniform(0.3, 1.5)
    base  = rng.uniform(5, 30)
    return base + _ar1(n, phi, sigma, rng)


def _lr_favorable(n, rng) -> np.ndarray:
    """Strong linear trend + small noise — Linear Regression tends to win."""
    slope  = rng.choice([-1, 1]) * rng.uniform(0.05, 0.3)
    noise  = rng.uniform(0.05, 0.5)
    base   = rng.uniform(5, 20)
    t      = np.arange(n, dtype=float)
    return base + slope * t + rng.normal(0, noise, n)


def _rf_favorable(n, rng) -> np.ndarray:
    """Non-linear, regime-switching, high complexity — RF tends to win."""
    base  = rng.uniform(5, 20)
    noise = rng.uniform(1.0, 4.0)
    # Piecewise non-linear with abrupt changes
    series = np.zeros(n)
    seg_len = max(10, n // 5)
    for i in range(0, n, seg_len):
        end = min(i + seg_len, n)
        level = rng.uniform(-5, 5)
        freq  = rng.uniform(0.05, 0.4)
        t     = np.arange(end - i)
        series[i:end] = level + 3 * np.sin(2 * np.pi * freq * t)
    return base + series + rng.normal(0, noise, n)


def _mixed(n, rng) -> np.ndarray:
    """Random combination of trend, seasonality, AR noise."""
    trend_kind = rng.choice(["none", "linear", "quadratic"])
    slope      = float(rng.uniform(-0.2, 0.2))
    period     = int(rng.choice([0, 7, 12, 24, 52]))
    amp        = float(rng.uniform(0, 4))
    phi        = float(rng.uniform(-0.3, 0.7))
    sigma      = float(rng.uniform(0.2, 3.0))
    base       = float(rng.uniform(0, 40))

    return (
        base
        + _trend(n, slope, trend_kind)
        + _seasonal(n, period, amp)
        + _ar1(n, phi, sigma, rng)
    )


# ── Public API ────────────────────────────────────────────────────────────────

def generate_synthetic_dataset(
    n_series: int = config.N_SYNTHETIC,
    min_len:  int = config.SYNTH_MIN_LEN,
    max_len:  int = config.SYNTH_MAX_LEN,
    seed:     int = config.RANDOM_STATE,
) -> list[dict]:
    """
    Generate n_series synthetic instances, balanced across profile types
    so the meta-dataset has representation for all algorithm classes.
    """
    rng = np.random.default_rng(seed)

    # Roughly equal split across profiles
    profiles = ["arima", "lr", "rf", "mixed"]
    profile_seq = (profiles * (n_series // len(profiles) + 1))[:n_series]
    rng.shuffle(profile_seq)

    instances = []
    for profile in profile_seq:
        n = int(rng.integers(min_len, max_len))

        if profile == "arima":
            values = _arima_favorable(n, rng)
            params = {"profile": "arima_favorable"}
        elif profile == "lr":
            values = _lr_favorable(n, rng)
            params = {"profile": "lr_favorable"}
        elif profile == "rf":
            values = _rf_favorable(n, rng)
            params = {"profile": "rf_favorable"}
        else:
            values = _mixed(n, rng)
            params = {"profile": "mixed"}

        instances.append({
            "values":      values,
            "start_idx":   0,
            "start_ts":    None,
            "length":      n,
            "source":      "synthetic",
            "is_real":     False,
            "synth_params": params,
        })

    logger.info(
        f"Generated {n_series} synthetic series "
        f"({profile_seq.count('arima')} ARIMA-favorable, "
        f"{profile_seq.count('lr')} LR-favorable, "
        f"{profile_seq.count('rf')} RF-favorable, "
        f"{profile_seq.count('mixed')} mixed)"
    )
    return instances
