"""
utils.py — Shared helper functions used across the pipeline.
"""

import os, json, logging
import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ── I/O helpers ───────────────────────────────────────────────────────────────

def save_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)

def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

def save_joblib(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)

def load_joblib(path: str):
    return joblib.load(path)


# ── Metric helpers ────────────────────────────────────────────────────────────

def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


# ── Time-series helpers ───────────────────────────────────────────────────────

def make_lag_features(series: np.ndarray, n_lags: int) -> tuple:
    """Return (X, y) where X contains lag columns and y is the target."""
    df = pd.DataFrame({"y": series})
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()
    return df.drop(columns="y").values, df["y"].values


def check_artifacts_exist(paths: list) -> bool:
    return all(os.path.exists(p) for p in paths)
