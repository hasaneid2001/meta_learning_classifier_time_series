"""
config.py — Central configuration for the meta-learning pipeline.
All paths, hyperparameters, and defaults live here.
"""

import os

# ── Project root ──────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_RAW   = os.path.join(ROOT_DIR, "data", "raw")
DATA_PROC  = os.path.join(ROOT_DIR, "data", "processed")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
OUTPUTS    = os.path.join(ROOT_DIR, "outputs")
FIGURES    = os.path.join(OUTPUTS, "figures")
TABLES     = os.path.join(OUTPUTS, "tables")
ARTIFACTS  = os.path.join(OUTPUTS, "artifacts")

for _d in [DATA_RAW, DATA_PROC, MODELS_DIR, FIGURES, TABLES, ARTIFACTS]:
    os.makedirs(_d, exist_ok=True)

# ── Dataset paths ─────────────────────────────────────────────────────────────
ENERGY_PATH     = os.path.join(DATA_RAW, "energydata_complete.csv")
AIRQUALITY_PATH = os.path.join(DATA_RAW, "AirQualityUCI.csv")
METRO_PATH      = os.path.join(DATA_RAW, "Metro_Interstate_Traffic_Volume.csv.gz")
PLANT_PATH      = os.path.join(DATA_RAW, "Plant_1_Generation_Data.csv")
JENA_PATH       = os.path.join(DATA_RAW, "jena_climate_2009_2016.csv")
VIBRATION_PATH  = os.path.join(DATA_RAW, "vibration_data.csv")
WATER_PATH      = os.path.join(DATA_RAW, "water_demand_dataset.csv")
R2_PATH         = os.path.join(DATA_RAW, "R2.csv")

ENERGY_TARGET     = "Appliances"
AIRQUALITY_TARGET = "CO(GT)"

# ── Dataset registry — one entry per supported CSV ────────────────────────────
# window/stride/horizon are per-dataset recommendations based on frequency.
DATASET_REGISTRY = {
    "energy": {
        "label":     "Appliances Energy (10-min)",
        "path":      ENERGY_PATH,
        "target":    "Appliances",
        "freq_hint": "10min",
        "window": 432, "stride": 48, "horizon": 24,
        "note": "432 steps = 3 days · stride 8 h · horizon 4 h",
    },
    "airquality": {
        "label":     "Air Quality UCI (1-h)",
        "path":      AIRQUALITY_PATH,
        "target":    "CO(GT)",
        "freq_hint": "1h",
        "window": 168, "stride": 24, "horizon": 24,
        "note": "168 steps = 7 days · stride 1 day · horizon 1 day",
    },
    "metro": {
        "label":     "Metro Traffic Volume (1-h)",
        "path":      METRO_PATH,
        "target":    "traffic_volume",
        "freq_hint": "1h",
        "window": 168, "stride": 24, "horizon": 24,
        "note": "168 steps = 7 days · stride 1 day · horizon 1 day",
    },
    "plant": {
        "label":     "Solar Plant Generation (15-min)",
        "path":      PLANT_PATH,
        "target":    "AC_POWER",
        "freq_hint": "15min",
        "window": 288, "stride": 48, "horizon": 24,
        "note": "288 steps = 3 days · stride 12 h · horizon 6 h",
    },
    "jena": {
        "label":     "Jena Climate (10-min)",
        "path":      JENA_PATH,
        "target":    "T (degC)",
        "freq_hint": "10min",
        "window": 432, "stride": 48, "horizon": 24,
        "note": "432 steps = 3 days · stride 8 h · horizon 4 h",
    },
    "vibration": {
        "label":     "Vibration Sensor (10-min)",
        "path":      VIBRATION_PATH,
        "target":    "value",
        "freq_hint": "10min",
        "window": 48, "stride": 4, "horizon": 4,
        "note": "Tiny dataset (144 pts) — 48-step windows squeeze ~25 instances",
    },
    "water": {
        "label":     "Water Demand (daily)",
        "path":      WATER_PATH,
        "target":    "Water_Consumption",
        "freq_hint": "1d",
        "window": 30, "stride": 7, "horizon": 7,
        "note": "30-day windows · stride 1 week · horizon 1 week",
    },
    "r2": {
        "label":     "R2 IoT Sensor (resampled 5-min)",
        "path":      R2_PATH,
        "target":    "usage_value",
        "freq_hint": "5min",
        "window": 576, "stride": 144, "horizon": 12,
        "note": "Multi-sensor, top sensor resampled 5-min · horizon 1 h",
    },
}

# ── Windowing ─────────────────────────────────────────────────────────────────
WINDOW_SIZE   = 168        # 1 week of hourly data — covers 1 full daily cycle ×7
STRIDE        = 48         # step between windows (~70% overlap → many instances)
MIN_WINDOW    = 60         # ≥ 2× the 24-period seasonality so ETS can fit
MAX_NAN_FRAC  = 0.10       # skip windows with >10% NaN

# ── Synthetic data ────────────────────────────────────────────────────────────
N_SYNTHETIC   = 100        # 4 profiles × 25 each → balanced class diversity
SYNTH_MIN_LEN = 120        # ≥ 5× the 24-period seasonality
SYNTH_MAX_LEN = 300

# ── Forecasting models ────────────────────────────────────────────────────────
HORIZON       = 24         # forecast 1 full day ahead → more discriminative labels
TEST_FRAC     = 0.20       # fraction of window used as test set (168 → ~34 points)
N_LAGS        = 24         # 1 daily cycle of lag context for ML forecasters

# All available models — remove entries to skip during benchmarking.
# CNNBiLSTM is intentionally OFF by default — slow on short series.
ENABLED_MODELS = [
    "SeasonalNaive",
    "LinearRegression",
    "RandomForest",
    "GradientBoosting",
    "ARIMA",
    "ExponentialSmoothing",
    "Theta",
    "HybridARIMA_RF",
    "Ensemble",
]

# ── CNN + Bidirectional LSTM hyperparameters ──────────────────────────────────
CNN_SEQ_LEN    = 24
CNN_FILTERS    = 32
CNN_KERNEL     = 3
LSTM_UNITS     = 64
CNN_DROPOUT    = 0.2
CNN_BATCH_SIZE = 32
CNN_EPOCHS     = 50
CNN_PATIENCE   = 5

# ── Meta-learner ──────────────────────────────────────────────────────────────
META_TEST_SIZE  = 0.25
META_CV_FOLDS   = 5
RANDOM_STATE    = 42

# Algorithm families — collapse fine-grained algorithms into 5 strategy groups.
# This is essential for classifier accuracy: empirically the 9-class problem is
# dominated by random tie-breaking between near-equivalent models, while these
# 5 families are genuinely structurally distinguishable.
ALGORITHM_FAMILIES = {
    "SeasonalNaive":        "Smoothing",
    "ExponentialSmoothing": "Smoothing",
    "Theta":                "Smoothing",
    "ARIMA":                "ARIMA",
    "HybridARIMA_RF":       "ARIMA",
    "RandomForest":         "TreeML",
    "GradientBoosting":     "TreeML",
    "LinearRegression":     "Linear",
    "Ensemble":             "Ensemble",
}

# When labelling, treat any model within this RMSE % of the best as a tied winner.
# Tied-winner labeling: the family containing the most tied models becomes the label.
LABEL_TIE_THRESHOLD_PCT = 5.0

# Switch: predict algorithm families (5-class) vs raw model (9-class).
# Strongly recommend True — boosts F1-macro from ~0.18 to ~0.40+ in our data.
PREDICT_FAMILIES = True

# ── Artifact filenames ────────────────────────────────────────────────────────
META_DATASET_CSV   = os.path.join(TABLES,    "meta_dataset.csv")
BENCHMARK_CSV      = os.path.join(TABLES,    "benchmark_results.csv")
PREDICTIONS_PATH   = os.path.join(ARTIFACTS, "benchmark_predictions.joblib")
META_MODEL_PATH    = os.path.join(MODELS_DIR,"meta_classifier.joblib")
SCALER_PATH        = os.path.join(ARTIFACTS, "feature_scaler.joblib")
ENCODER_PATH       = os.path.join(ARTIFACTS, "label_encoder.joblib")
FEATURE_LIST_PATH  = os.path.join(ARTIFACTS, "feature_list.json")
EVAL_REPORT_PATH   = os.path.join(TABLES,    "evaluation_report.json")
