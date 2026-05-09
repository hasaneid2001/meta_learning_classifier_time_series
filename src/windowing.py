"""
windowing.py — Slice a preprocessed time series into many forecasting instances
using a sliding-window approach.
"""

import numpy as np
import pandas as pd
from src.utils import logger
from src import config


def sliding_windows(
    series: pd.Series,
    window_size: int  = config.WINDOW_SIZE,
    stride: int       = config.STRIDE,
    min_window: int | None = None,
    max_nan_frac: float = config.MAX_NAN_FRAC,
) -> list[dict]:
    # If caller didn't specify, use the smaller of WINDOW_SIZE and the global
    # MIN_WINDOW so small-window datasets (e.g. daily Water) aren't silently
    # rejected by a global floor.
    if min_window is None:
        min_window = min(config.MIN_WINDOW, window_size)
    """
    Slide a window across `series` and return a list of instance dicts.

    Each dict contains:
      - values   : np.ndarray of the window values
      - start_idx: integer position in the original series
      - start_ts : timestamp (if available)
      - length   : number of steps
    """
    values = series.values.astype(float)
    n      = len(values)
    instances = []

    for start in range(0, n - window_size + 1, stride):
        end    = start + window_size
        window = values[start:end]

        if len(window) < min_window:
            continue

        nan_frac = np.isnan(window).mean()
        if nan_frac > max_nan_frac:
            continue

        # Fill tiny gaps left in the window
        window = pd.Series(window).interpolate(limit=3).ffill().bfill().values

        instances.append({
            "values":    window,
            "start_idx": start,
            "start_ts":  series.index[start] if hasattr(series.index, "dtype") else start,
            "length":    len(window),
        })

    logger.info(f"Generated {len(instances)} windows (size={window_size}, stride={stride})")
    return instances


def generate_windows_for_dataset(
    preprocessed: dict,
    window_size: int | None = None,
    stride: int | None      = None,
    horizon: int | None     = None,
) -> list[dict]:
    """
    Generate windows from a preprocessed dataset dict.
    If window_size/stride/horizon are None, they are read from DATASET_REGISTRY
    for this dataset, falling back to global config defaults.
    """
    ds_name = preprocessed["name"]
    reg     = config.DATASET_REGISTRY.get(ds_name, {})

    window_size = window_size or reg.get("window", config.WINDOW_SIZE)
    stride      = stride      or reg.get("stride", config.STRIDE)
    horizon     = horizon     or reg.get("horizon", config.HORIZON)

    series  = preprocessed["target_series"]
    windows = sliding_windows(series, window_size=window_size, stride=stride)

    for w in windows:
        w["source"]   = ds_name
        w["is_real"]  = True
        w["horizon"]  = horizon   # carried into benchmarking

    return windows
