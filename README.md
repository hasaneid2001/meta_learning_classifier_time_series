# Supervised Meta-Learning for Algorithm Selection in Time-Series Prediction
### IoT Time-Series Forecasting Decision Support System

---

## Motivation

In IoT environments, new time-series datasets arrive constantly from sensors, appliances, and environmental monitors. Selecting the right forecasting algorithm for each dataset is a manual, time-consuming process. This project automates that decision using **meta-learning**: a supervised classifier trained to predict the best forecasting algorithm based on the statistical and structural properties of the input time series.

---

## Research Question

> *Can we train a machine learning model to predict which forecasting algorithm will perform best on a given time-series dataset, based only on the dataset's meta-features?*

---

## Methodology

The pipeline consists of seven stages:

1. **Load & Preprocess** — Two real IoT CSV datasets are loaded, timestamps are parsed, missing values are imputed, and cleaned series are saved.
2. **Window Generation** — Each dataset is sliced into many overlapping fixed-size windows using a sliding-window approach. Each window becomes one forecasting task instance.
3. **Synthetic Enrichment** — 50 synthetic time series with varied trend, seasonality, and noise are generated to enrich the meta-dataset.
4. **Meta-Feature Extraction** — 26 statistical and structural features are extracted from each instance (mean, variance, autocorrelation, ADF stationarity, entropy, trend/seasonality strength, etc.).
5. **Algorithm Benchmarking** — Four forecasting algorithms (Linear Regression, ARIMA, Random Forest, XGBoost) are benchmarked on each instance using MAE, RMSE, and MAPE. The best algorithm is selected per instance.
6. **Meta-Dataset Construction** — A table is assembled where rows = instances, columns = meta-features, and the label = best algorithm.
7. **Meta-Learner Training** — A Random Forest classifier (and competitors) is trained on the meta-dataset and evaluated rigorously.

---

## Datasets

| Dataset | File | Target Column | Frequency |
|---------|------|--------------|-----------|
| Appliances Energy Prediction | `energydata_complete.csv` | `Appliances` | 10 min |
| Air Quality UCI | `AirQualityUCI.csv` | `CO(GT)` | Hourly |

Place both files in `data/raw/`.

---

## Project Structure

```
ml_proj/
├── app.py                          # Streamlit UI
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                        # Original CSV files
│   └── processed/                  # Cleaned datasets
├── models/                         # Saved meta-classifier
├── outputs/
│   ├── figures/
│   ├── tables/                     # meta_dataset.csv, benchmark_results.csv
│   └── artifacts/                  # scaler, encoder, feature_list
└── src/
    ├── config.py                   # Central configuration
    ├── data_loader.py              # Dataset loading
    ├── preprocessing.py            # Cleaning & imputation
    ├── windowing.py                # Sliding window generation
    ├── synthetic_generator.py      # Synthetic series creation
    ├── meta_features.py            # 26 meta-feature extractors
    ├── forecasting_models.py       # LR, ARIMA, RF, XGBoost wrappers
    ├── benchmarking.py             # Per-instance benchmarking
    ├── meta_dataset_builder.py     # Meta-dataset assembly
    ├── meta_learner.py             # Meta-classifier training
    ├── evaluation.py               # Plotly charts
    ├── inference.py                # Prediction for new datasets
    └── utils.py                    # Shared utilities
```

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place your datasets
cp energydata_complete.csv data/raw/
cp AirQualityUCI.csv       data/raw/
```

---

## Running the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Training Mode

1. Navigate to **Training Pipeline** in the sidebar.
2. Optionally adjust configuration (window size, stride, synthetic count, enabled models).
3. Click **Run Training Pipeline**.
4. Monitor progress and review the training summary, benchmark results, and model performance.

Trained artifacts are saved automatically to `models/` and `outputs/`.

---

## Inference Mode

1. Navigate to **Upload & Recommend**.
2. Upload any CSV file with a time-series column.
3. Select the timestamp column (optional) and target column.
4. Click **Predict Best Algorithm**.
5. Review the recommendation, class probabilities, extracted meta-features, and optionally a forecast plot.

---

## Expected Outputs

After training:
- `models/meta_classifier.joblib` — trained meta-classifier
- `outputs/artifacts/feature_scaler.joblib` — StandardScaler
- `outputs/artifacts/label_encoder.joblib` — LabelEncoder
- `outputs/artifacts/feature_list.json` — list of feature names
- `outputs/tables/meta_dataset.csv` — full meta-dataset
- `outputs/tables/benchmark_results.csv` — benchmark scores
- `outputs/tables/evaluation_report.json` — full evaluation metrics

---

## Key Results

The meta-learner is compared against two baselines:
- **Random choice**: accuracy = 1/K where K is the number of algorithms
- **Majority-always**: always predicts the most common winner

Feature importance analysis reveals which meta-features (e.g., trend strength, autocorrelation, stationarity) most influence algorithm selection.

---

## Authors

University Machine Learning Course Project — 2025/2026
