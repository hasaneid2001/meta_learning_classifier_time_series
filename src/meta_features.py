"""
meta_features.py — Extract scale-invariant statistical and structural meta-features
from a univariate time-series array.

DESIGN PRINCIPLES:
1. Scale invariance — the same series at 10× the magnitude should produce the
   same features. This means we either normalize the series first or use ratio
   features (cv, R², rate-of-change). Raw mean/std/min/max are dropped because
   the meta-learner was just memorising "this looks like Jena temperature scale".
2. Dynamics over moments — what differentiates algorithm winners isn't HOW BIG
   the values are, but HOW THEY MOVE: autocorrelation pattern, periodicity,
   complexity, predictability. New features below capture exactly that.
3. Robust extraction — every block is wrapped in try/except so a single bad
   feature doesn't kill the whole instance.
"""

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.signal import periodogram
from statsmodels.tsa.stattools import acf, pacf, adfuller
from src.utils import logger


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_zscore(v: np.ndarray) -> np.ndarray:
    """Z-score normalisation that survives constant series."""
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else v - v.mean()


def _hurst_exponent(v: np.ndarray) -> float:
    """
    Rescaled-range estimator of the Hurst exponent.
    H ≈ 0.5 → random walk; H > 0.5 → trending/persistent; H < 0.5 → mean-reverting.
    """
    n = len(v)
    if n < 20:
        return 0.5
    lags = np.unique(np.logspace(0.5, np.log10(n // 4), num=10).astype(int))
    rs = []
    for lag in lags:
        chunks = n // lag
        if chunks < 2: continue
        r_s = []
        for i in range(chunks):
            chunk = v[i * lag:(i + 1) * lag]
            mean_adj = chunk - chunk.mean()
            cum_dev = mean_adj.cumsum()
            r = cum_dev.max() - cum_dev.min()
            s = chunk.std()
            if s > 1e-9:
                r_s.append(r / s)
        if r_s:
            rs.append((lag, np.mean(r_s)))
    if len(rs) < 3:
        return 0.5
    lags_arr, rs_arr = zip(*rs)
    slope, _, _, _, _ = sp_stats.linregress(np.log(lags_arr), np.log(rs_arr))
    return float(np.clip(slope, 0.0, 1.0))


def _sample_entropy(v: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """
    Sample entropy: regularity of the series. Lower = more predictable.
    Using small m (=2) for speed.
    """
    n = len(v)
    if n < m + 2:
        return 0.0
    r = r_factor * v.std()
    if r < 1e-9:
        return 0.0

    def _phi(mm):
        # Vectorised template matching — O(n^2 * mm) but n is small
        x = np.array([v[i:i + mm] for i in range(n - mm + 1)])
        # Chebyshev distance between every pair
        cnt = 0
        N = len(x)
        for i in range(N):
            d = np.max(np.abs(x - x[i]), axis=1)
            cnt += (d <= r).sum() - 1   # exclude self-match
        return cnt / (N * (N - 1) + 1e-12)

    a = _phi(m + 1)
    b = _phi(m)
    if a < 1e-12 or b < 1e-12:
        return 0.0
    return float(-np.log(a / b))


def _spectral_entropy(v: np.ndarray) -> float:
    """Shannon entropy of the normalised power spectrum."""
    try:
        _, psd = periodogram(v - v.mean())
        psd = psd[psd > 0]
        if len(psd) == 0:
            return 0.0
        p = psd / psd.sum()
        return float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))
    except Exception:
        return 0.0


def _detect_period(v: np.ndarray) -> tuple[int, float]:
    """
    Detect dominant seasonal period via FFT.
    Returns (period_in_steps, strength_ratio).
    Strength is dominant freq power / total spectral power.
    """
    n = len(v)
    if n < 8:
        return 0, 0.0
    try:
        fft_vals = np.abs(np.fft.rfft(v - v.mean())) ** 2
        fft_vals[0] = 0  # remove DC
        total_power = fft_vals.sum() + 1e-12
        # Restrict period to [2, n//2]
        valid_idx = np.arange(2, n // 2)
        if len(valid_idx) == 0:
            return 0, 0.0
        valid_power = fft_vals[1:n // 2]
        if len(valid_power) == 0 or valid_power.sum() == 0:
            return 0, 0.0
        peak_idx = int(np.argmax(valid_power)) + 1
        period = n // peak_idx if peak_idx > 0 else 0
        strength = float(fft_vals[peak_idx] / total_power)
        return period, strength
    except Exception:
        return 0, 0.0


def _mean_crossing_rate(v: np.ndarray) -> float:
    """How often the series crosses its mean (per step). Higher = noisier/oscillatory."""
    if len(v) < 2:
        return 0.0
    centred = v - v.mean()
    crossings = np.sum(np.diff(np.sign(centred)) != 0)
    return float(crossings / len(v))


# ── Core extractor ────────────────────────────────────────────────────────────

def extract_meta_features(values: np.ndarray) -> dict:
    """Extract scale-invariant meta-features from a 1-D time-series array."""
    v_raw = np.asarray(values, dtype=float)
    v_raw = v_raw[~np.isnan(v_raw)]
    n = len(v_raw)
    feats: dict = {}

    if n < 5:
        # Too short — return zeros for everything
        for k in FEATURE_COLUMNS:
            feats[k] = 0.0
        feats["length"] = float(n)
        return feats

    # Z-normalise once for scale-invariant features
    v = _safe_zscore(v_raw)

    # ── Length & basic shape ─────────────────────────────────────────────────
    feats["length"]   = float(n)
    feats["cv"]       = float(v_raw.std() / abs(v_raw.mean())) if abs(v_raw.mean()) > 1e-9 else 0.0
    feats["skewness"] = float(sp_stats.skew(v))
    feats["kurtosis"] = float(sp_stats.kurtosis(v))

    # IQR / std ratio: normality proxy (1.349 for Gaussian)
    q75, q25 = np.percentile(v_raw, [75, 25])
    feats["iqr_std_ratio"] = float((q75 - q25) / (v_raw.std() + 1e-12))

    # ── Distributional entropy ───────────────────────────────────────────────
    counts, _ = np.histogram(v, bins=10)
    probs     = counts / counts.sum()
    probs     = probs[probs > 0]
    feats["entropy"] = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(10))

    # ── Autocorrelation block ────────────────────────────────────────────────
    try:
        n_lags = min(48, n // 3)
        ac     = acf(v, nlags=n_lags, fft=True)
        feats["acf_lag1"]      = float(ac[1]) if len(ac) > 1 else 0.0
        feats["acf_lag2"]      = float(ac[2]) if len(ac) > 2 else 0.0
        feats["acf_lag5"]      = float(ac[5]) if len(ac) > 5 else 0.0
        feats["acf_lag10"]     = float(ac[10]) if len(ac) > 10 else 0.0
        feats["mean_abs_acf"]  = float(np.mean(np.abs(ac[1:])))
        feats["max_abs_acf"]   = float(np.max(np.abs(ac[1:])))
        feats["first_acf_zero"]= float(np.argmax(np.abs(ac[1:]) < 0.1) + 1) if len(ac) > 1 else 0.0
    except Exception:
        for k in ("acf_lag1","acf_lag2","acf_lag5","acf_lag10",
                  "mean_abs_acf","max_abs_acf","first_acf_zero"):
            feats[k] = 0.0

    # ── Partial ACF (signature of AR-process order) ──────────────────────────
    try:
        pac = pacf(v, nlags=min(10, n // 4 - 1))
        feats["pacf_lag1"]    = float(pac[1]) if len(pac) > 1 else 0.0
        feats["pacf_lag2"]    = float(pac[2]) if len(pac) > 2 else 0.0
        feats["mean_abs_pacf"]= float(np.mean(np.abs(pac[1:])))
    except Exception:
        for k in ("pacf_lag1","pacf_lag2","mean_abs_pacf"):
            feats[k] = 0.0

    # ── Trend ────────────────────────────────────────────────────────────────
    try:
        t = np.arange(n)
        slope, intercept, r_value, _, _ = sp_stats.linregress(t, v)  # on z-scored
        feats["trend_strength"] = float(r_value ** 2)
        feats["trend_slope_n"]  = float(slope)         # normalised slope
        residual = v - (intercept + slope * t)
        feats["seasonality_strength"] = float(1 - np.var(residual) / (np.var(v) + 1e-12))
    except Exception:
        feats["trend_strength"] = 0.0
        feats["trend_slope_n"]  = 0.0
        feats["seasonality_strength"] = 0.0

    # ── Stationarity ─────────────────────────────────────────────────────────
    try:
        adf_result = adfuller(v, autolag="AIC", maxlag=min(12, n // 5 - 1))
        feats["adf_pvalue"]    = float(adf_result[1])
        feats["is_stationary"] = float(adf_result[1] < 0.05)
    except Exception:
        feats["adf_pvalue"]    = 1.0
        feats["is_stationary"] = 0.0

    # ── Period detection (NEW — replaces dominant_freq_idx for clarity) ──────
    period, strength = _detect_period(v)
    feats["dominant_period"]   = float(period)
    feats["period_strength"]   = float(strength)
    # Period normalised by length — scale invariant
    feats["period_ratio"]      = float(period / n) if n > 0 else 0.0

    # ── Spectral entropy (NEW) ───────────────────────────────────────────────
    feats["spectral_entropy"] = _spectral_entropy(v)

    # ── Hurst exponent (NEW — long-memory / persistence) ─────────────────────
    feats["hurst"] = _hurst_exponent(v)

    # ── Sample entropy (NEW — regularity / predictability) ───────────────────
    # Limit to 500 points to keep extraction fast on large windows
    feats["sample_entropy"] = _sample_entropy(v[:500])

    # ── Differences-based dynamics ───────────────────────────────────────────
    try:
        diffs = np.diff(v)
        feats["diff_std_ratio"] = float(np.std(diffs))                # std of z-diffs
        feats["diff_kurt"]      = float(sp_stats.kurtosis(diffs))      # heavy tails of changes
        feats["diff_acf1"]      = float(np.corrcoef(diffs[:-1], diffs[1:])[0, 1]) if len(diffs) > 2 else 0.0
        feats["diff_skew"]      = float(sp_stats.skew(diffs))
    except Exception:
        for k in ("diff_std_ratio","diff_kurt","diff_acf1","diff_skew"):
            feats[k] = 0.0

    # ── Mean-crossing rate (NEW) ─────────────────────────────────────────────
    feats["mean_crossing_rate"] = _mean_crossing_rate(v)

    # ── Stability (rolling-window std variability) ───────────────────────────
    try:
        win = max(5, n // 8)
        roll_std = pd.Series(v).rolling(win).std().dropna().values
        feats["rolling_std_cv"] = float(roll_std.std() / (roll_std.mean() + 1e-12))
    except Exception:
        feats["rolling_std_cv"] = 0.0

    return feats


def extract_features_for_instance(instance: dict) -> dict:
    """Wrapper: extract features and attach instance metadata."""
    feats = extract_meta_features(instance["values"])
    feats["source"]  = instance.get("source", "unknown")
    feats["is_real"] = int(instance.get("is_real", True))
    feats["length"]  = float(instance.get("length", len(instance["values"])))
    return feats


# Updated feature columns — 30 scale-invariant + dynamics features
FEATURE_COLUMNS = [
    # Shape (scale-invariant)
    "length", "cv", "skewness", "kurtosis", "iqr_std_ratio", "entropy",
    # Autocorrelation
    "acf_lag1", "acf_lag2", "acf_lag5", "acf_lag10",
    "mean_abs_acf", "max_abs_acf", "first_acf_zero",
    # Partial ACF (AR signature)
    "pacf_lag1", "pacf_lag2", "mean_abs_pacf",
    # Trend & seasonality
    "trend_strength", "trend_slope_n", "seasonality_strength",
    # Stationarity
    "adf_pvalue", "is_stationary",
    # Period & spectrum
    "dominant_period", "period_strength", "period_ratio", "spectral_entropy",
    # Long-memory / regularity
    "hurst", "sample_entropy",
    # Differences
    "diff_std_ratio", "diff_kurt", "diff_acf1", "diff_skew",
    # Dynamics
    "mean_crossing_rate", "rolling_std_cv",
]
