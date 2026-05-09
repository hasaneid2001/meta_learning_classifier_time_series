"""
preprocessing.py — Clean each dataset, produce a univariate target series,
and generate a preprocessing summary report.
"""

import pandas as pd
import numpy as np
import os
from src.utils import logger
from src import config


def clean_series(series: pd.Series) -> pd.Series:
    """Interpolate short gaps; forward/back fill remaining edges."""
    s = series.copy()
    # Linear interpolation for small gaps (≤6 steps)
    s = s.interpolate(method="linear", limit=6, limit_direction="both")
    s = s.ffill().bfill()
    return s


def preprocess_dataset(dataset: dict, target_col: str | None = None) -> dict:
    """
    Clean a dataset dict and return an augmented dict with:
      - df_clean: cleaned full DataFrame
      - target_series: cleaned univariate target pd.Series
      - report: preprocessing summary
    """
    df: pd.DataFrame = dataset["df"].copy()
    target = target_col or dataset["target"]

    # ── Validate target ──────────────────────────────────────────────────────
    if target not in df.columns:
        available = [c for c in df.columns if df[c].dtype in [np.float64, np.int64]]
        target = available[0] if available else df.columns[0]
        logger.warning(f"Target '{target}' not found; using '{target}' instead.")

    # ── Remove duplicate timestamps ──────────────────────────────────────────
    n_dupes = df.index.duplicated().sum()
    df = df[~df.index.duplicated(keep="first")]

    # ── Missing value report (before cleaning) ───────────────────────────────
    missing_before = df[target].isna().sum()
    missing_frac   = missing_before / len(df) if len(df) > 0 else 0

    # ── Clean target column ──────────────────────────────────────────────────
    df[target] = clean_series(df[target])

    # ── Drop rows where target is still NaN ─────────────────────────────────
    df = df.dropna(subset=[target])

    # ── Summary report ───────────────────────────────────────────────────────
    target_series = df[target].astype(float)
    report = {
        "dataset":        dataset["name"],
        "target_column":  target,
        "n_rows":         len(df),
        "n_cols":         df.shape[1],
        "time_start":     str(df.index.min()),
        "time_end":       str(df.index.max()),
        "duplicates_removed": int(n_dupes),
        "missing_before": int(missing_before),
        "missing_frac":   round(float(missing_frac), 4),
        "target_mean":    round(float(target_series.mean()), 4),
        "target_std":     round(float(target_series.std()), 4),
        "target_min":     round(float(target_series.min()), 4),
        "target_max":     round(float(target_series.max()), 4),
        "freq_hint":      dataset.get("freq_hint", "unknown"),
    }

    logger.info(
        f"[{dataset['name']}] Preprocessed → {len(df)} rows, "
        f"target='{target}', missing_frac={missing_frac:.2%}"
    )

    # ── Save cleaned dataset ─────────────────────────────────────────────────
    out_path = os.path.join(config.DATA_PROC, f"{dataset['name']}_clean.csv")
    df.to_csv(out_path)
    logger.info(f"Saved cleaned dataset → {out_path}")

    return {
        **dataset,
        "df_clean":      df,
        "target_series": target_series,
        "target":        target,
        "report":        report,
    }


def preprocess_all(datasets: list, target_overrides: dict | None = None) -> list:
    """Preprocess a list of dataset dicts. target_overrides maps name→target."""
    target_overrides = target_overrides or {}
    return [
        preprocess_dataset(ds, target_overrides.get(ds["name"]))
        for ds in datasets
    ]
