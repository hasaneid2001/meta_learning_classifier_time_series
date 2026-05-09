"""
data_loader.py — Load and initially parse all supported IoT/time-series datasets.
Each loader returns a standard dict: {name, df, target, freq_hint, path}.
"""

import gzip
import pandas as pd
import numpy as np
import os
from src.utils import logger


# ── Existing datasets ─────────────────────────────────────────────────────────

def load_energy_dataset(path: str) -> dict:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["date"], infer_datetime_format=True)
    df = df.drop(columns=["date"]).set_index("timestamp").sort_index()
    df.columns = [c.strip() for c in df.columns]
    df = df.replace(-9999, np.nan)
    logger.info(f"Energy: {df.shape[0]} rows")
    return {"name": "energy", "df": df, "target": "Appliances",
            "freq_hint": "10min", "path": path}


def load_airquality_dataset(path: str) -> dict:
    df = pd.read_csv(path, sep=";", decimal=",", na_values=[-200, "-200"])
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Date", "Time"])
    df["timestamp"] = pd.to_datetime(
        df["Date"].str.strip() + " " + df["Time"].str.strip(),
        format="%d/%m/%Y %H.%M.%S", errors="coerce",
    )
    df = df.drop(columns=["Date", "Time"], errors="ignore")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    logger.info(f"Air Quality: {df.shape[0]} rows")
    return {"name": "airquality", "df": df, "target": "CO(GT)",
            "freq_hint": "1h", "path": path}


# ── New datasets ──────────────────────────────────────────────────────────────

def load_metro_dataset(path: str) -> dict:
    """Metro Interstate Traffic Volume (hourly, compressed CSV)."""
    with gzip.open(path, "rt") as f:
        df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["date_time"], infer_datetime_format=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    df = df.drop(columns=["date_time"], errors="ignore")
    # Keep only numeric columns
    df = df.select_dtypes(include=[np.number])
    logger.info(f"Metro Traffic: {df.shape[0]} rows")
    return {"name": "metro", "df": df, "target": "traffic_volume",
            "freq_hint": "1h", "path": path}


def load_plant_dataset(path: str) -> dict:
    """Solar Plant Generation (15-min). Aggregates all inverters by timestamp."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["DATE_TIME"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    # Sum AC_POWER across all inverters per timestamp → total plant output
    df_agg = df.groupby("timestamp")[["DC_POWER", "AC_POWER", "DAILY_YIELD"]].sum()
    df_agg = df_agg.sort_index()
    logger.info(f"Solar Plant: {df_agg.shape[0]} rows (aggregated across inverters)")
    return {"name": "plant", "df": df_agg, "target": "AC_POWER",
            "freq_hint": "15min", "path": path}


def load_jena_dataset(path: str) -> dict:
    """Jena Climate dataset (10-min, temperature as target)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    ts_col = "Date Time" if "Date Time" in df.columns else df.columns[0]
    df["timestamp"] = pd.to_datetime(df[ts_col], infer_datetime_format=True, errors="coerce")
    df = df.drop(columns=[ts_col], errors="ignore")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    logger.info(f"Jena Climate: {df.shape[0]} rows")
    return {"name": "jena", "df": df, "target": "T (degC)",
            "freq_hint": "10min", "path": path}


def load_vibration_dataset(path: str) -> dict:
    """Vibration sensor data (10-min steps)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"], infer_datetime_format=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    logger.info(f"Vibration: {df.shape[0]} rows")
    return {"name": "vibration", "df": df[["value"]], "target": "value",
            "freq_hint": "10min", "path": path}


def load_water_dataset(path: str) -> dict:
    """Water demand (daily)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    ts_col = "Date" if "Date" in df.columns else df.columns[0]
    df["timestamp"] = pd.to_datetime(df[ts_col], infer_datetime_format=True, errors="coerce")
    df = df.drop(columns=[ts_col], errors="ignore")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    logger.info(f"Water Demand: {df.shape[0]} rows")
    return {"name": "water", "df": df, "target": "Water_Consumption",
            "freq_hint": "1d", "path": path}


def load_r2_dataset(path: str) -> dict:
    """
    R2 multi-sensor IoT data. Picks the sensor with the most readings,
    resamples to 1-minute intervals (mean aggregation).
    """
    # Read in chunks to avoid OOM on 8.4M rows
    chunks = []
    for chunk in pd.read_csv(path, chunksize=500_000,
                              usecols=["sensor_id", "timestamp", "usage_value"]):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], infer_datetime_format=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["usage_value"] = pd.to_numeric(df["usage_value"], errors="coerce")

    # Pick the sensor_id with the most readings
    top_sensor = df["sensor_id"].value_counts().idxmax()
    df = df[df["sensor_id"] == top_sensor].set_index("timestamp").sort_index()
    df = df[["usage_value"]]

    # Resample to 5-min mean — captures sub-hourly patterns while keeping
    # daily seasonality (288 steps) within reach of the configured window.
    df = df.resample("5min").mean()
    logger.info(f"R2 IoT (sensor {top_sensor}): {len(df)} rows after 5-min resample")
    return {"name": "r2", "df": df, "target": "usage_value",
            "freq_hint": "5min", "path": path}


# ── Registry dispatcher ────────────────────────────────────────────────────────

_LOADERS = {
    "energy":     load_energy_dataset,
    "airquality": load_airquality_dataset,
    "metro":      load_metro_dataset,
    "plant":      load_plant_dataset,
    "jena":       load_jena_dataset,
    "vibration":  load_vibration_dataset,
    "water":      load_water_dataset,
    "r2":         load_r2_dataset,
}


def load_selected_datasets(dataset_keys: list[str]) -> list[dict]:
    """Load and return datasets for the given registry keys (skips missing files)."""
    from src import config
    results = []
    for key in dataset_keys:
        meta = config.DATASET_REGISTRY.get(key)
        if meta is None:
            logger.warning(f"Unknown dataset key '{key}' — skipped.")
            continue
        if not os.path.exists(meta["path"]):
            logger.warning(f"Dataset '{key}' not found at {meta['path']} — skipped.")
            continue
        try:
            ds = _LOADERS[key](meta["path"])
            results.append(ds)
        except Exception as e:
            logger.error(f"Failed to load '{key}': {e}")
    return results


# ── Legacy compat ─────────────────────────────────────────────────────────────

def load_datasets(energy_path: str, airquality_path: str) -> list:
    """Kept for backward compatibility — loads only the original two datasets."""
    datasets = []
    if os.path.exists(energy_path):
        datasets.append(load_energy_dataset(energy_path))
    else:
        logger.warning(f"Energy dataset not found at {energy_path}")
    if os.path.exists(airquality_path):
        datasets.append(load_airquality_dataset(airquality_path))
    else:
        logger.warning(f"Air Quality dataset not found at {airquality_path}")
    return datasets
