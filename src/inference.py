"""
inference.py — Load saved artifacts and predict the best forecasting algorithm
for a newly uploaded time-series dataset.
"""

import numpy as np
import pandas as pd
from src.utils import load_joblib, load_json, logger
from src.meta_features import extract_meta_features, FEATURE_COLUMNS
from src.preprocessing import clean_series
from src.forecasting_models import get_forecasters
from src.utils import mae, rmse, mape
from src import config


def load_artifacts() -> dict:
    """Load saved model, scaler, encoder, and feature list."""
    return {
        "model":    load_joblib(config.META_MODEL_PATH),
        "scaler":   load_joblib(config.SCALER_PATH),
        "encoder":  load_joblib(config.ENCODER_PATH),
        "features": load_json(config.FEATURE_LIST_PATH),
    }


# Family → representative model used to actually run the forecast
# (best representative within the family that handles all data types well)
_FAMILY_REPRESENTATIVE = {
    "Smoothing":  "ExponentialSmoothing",
    "ARIMA":      "ARIMA",
    "TreeML":     "RandomForest",
    "Linear":     "LinearRegression",
    "Ensemble":   "Ensemble",
}


def predict_best_algorithm(series: np.ndarray, artifacts: dict) -> dict:
    """
    Given a 1-D time-series array and loaded artifacts, return:
      - predicted_label: family or model name (depending on training mode)
      - predicted_model: a concrete forecaster name to actually run
      - probabilities: dict {label: probability}
      - meta_features: dict
    """
    feats_dict = extract_meta_features(series)
    features   = artifacts["features"]
    X_row      = np.array([feats_dict.get(f, np.nan) for f in features]).reshape(1, -1)
    X_scaled   = artifacts["scaler"].transform(X_row)

    model    = artifacts["model"]
    encoder  = artifacts["encoder"]
    y_pred   = int(model.predict(X_scaled)[0])
    pred_label = encoder.inverse_transform([y_pred])[0]

    # If we predicted a family name, map to its representative concrete model
    pred_model = _FAMILY_REPRESENTATIVE.get(pred_label, pred_label)

    probs = {}
    if hasattr(model, "predict_proba"):
        prob_arr = model.predict_proba(X_scaled)[0]
        probs    = {cls: round(float(p), 4)
                    for cls, p in zip(encoder.classes_, prob_arr)}

    return {
        "predicted_label": pred_label,    # what classifier output (family or model)
        "predicted_model": pred_model,    # concrete forecaster name to run
        "probabilities":   probs,
        "meta_features":   feats_dict,
    }


def run_recommended_forecast(
    series: np.ndarray,
    model_name: str,
    test_frac: float = config.TEST_FRAC,
    horizon: int     = config.HORIZON,
) -> dict:
    """
    Fit and run the recommended forecasting model on the given series.
    Returns train, test, predictions, and metrics.
    """
    n         = len(series)
    test_size = max(1, min(horizon, int(n * test_frac)))
    train     = series[: n - test_size]
    test      = series[n - test_size :]

    forecasters = {fc.name: fc for fc in get_forecasters()}
    if model_name not in forecasters:
        return {"error": f"Model '{model_name}' not available."}

    fc = forecasters[model_name]
    try:
        fc.fit(train)
        preds = fc.predict(len(test))
        return {
            "train":  train,
            "test":   test,
            "preds":  preds,
            "model":  model_name,
            "metrics": {
                "mae":  round(mae(test, preds), 4),
                "rmse": round(rmse(test, preds), 4),
                "mape": round(mape(test, preds), 4),
            },
        }
    except Exception as e:
        return {"error": str(e)}


def run_forecast_backtest(
    series: np.ndarray,
    split_idx: int,
    horizon: int,
    model_name: str,
    train_window: int | None = None,
) -> dict:
    """
    Backtest mode: train on series up to split_idx, forecast `horizon` steps,
    compare against the actual values series[split_idx : split_idx + horizon].

    train_window=None  → use everything before split_idx
    train_window=N     → use only the last N points before split_idx
    """
    n = len(series)
    split_idx = max(1, min(split_idx, n - 1))
    horizon   = max(1, min(horizon, n - split_idx))

    train_start = max(0, split_idx - train_window) if train_window else 0
    train = np.asarray(series[train_start:split_idx], dtype=float)
    test  = np.asarray(series[split_idx:split_idx + horizon], dtype=float)

    forecasters = {fc.name: fc for fc in get_forecasters()}
    if model_name not in forecasters:
        return {"error": f"Model '{model_name}' not available."}

    fc = forecasters[model_name]
    try:
        fc.fit(train)
        preds = fc.predict(len(test))
        return {
            "mode":      "backtest",
            "train":     train,
            "test":      test,
            "preds":     preds,
            "split_idx": split_idx,
            "model":     model_name,
            "metrics": {
                "mae":  round(mae(test, preds), 4),
                "rmse": round(rmse(test, preds), 4),
                "mape": round(mape(test, preds), 4),
            },
        }
    except Exception as e:
        return {"error": str(e)}


def run_forecast_future(
    series: np.ndarray,
    horizon: int,
    model_name: str,
    train_window: int | None = None,
) -> dict:
    """
    Future mode: train on the (optionally trimmed) series, forecast `horizon`
    steps beyond the last observation. No ground truth → no metrics.
    """
    s = np.asarray(series, dtype=float)
    train_start = max(0, len(s) - train_window) if train_window else 0
    train = s[train_start:]

    forecasters = {fc.name: fc for fc in get_forecasters()}
    if model_name not in forecasters:
        return {"error": f"Model '{model_name}' not available."}

    fc = forecasters[model_name]
    try:
        fc.fit(train)
        preds = fc.predict(int(horizon))
        return {
            "mode":  "future",
            "train": train,
            "preds": preds,
            "model": model_name,
        }
    except Exception as e:
        return {"error": str(e)}


def parse_uploaded_csv(
    file_obj,
    timestamp_col: str | None,
    target_col: str,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Parse a user-uploaded CSV file into a cleaned pd.Series.
    Returns (series, raw_df).
    """
    df = pd.read_csv(file_obj)
    df.columns = [c.strip() for c in df.columns]

    if timestamp_col and timestamp_col in df.columns:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], infer_datetime_format=True, errors="coerce")
        df = df.dropna(subset=[timestamp_col]).sort_values(timestamp_col)
        df = df.set_index(timestamp_col)

    if target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' not found. Available: {list(df.columns)}")

    series = pd.to_numeric(df[target_col], errors="coerce")
    series = clean_series(series)
    series = series.dropna()

    return series, df
