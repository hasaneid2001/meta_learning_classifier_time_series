# ML Project Workflow Explanation

This file explains what happens in the project, especially what happens to the two hardcoded CSV files and where benchmarking/training occurs.

## 1. Hardcoded CSV Files

The two default dataset paths are defined in:

```text
src/config.py
```

The important lines are:

```python
ENERGY_PATH = os.path.join(DATA_RAW, "energydata_complete.csv")
AIRQUALITY_PATH = os.path.join(DATA_RAW, "AirQualityUCI.csv")
```

So the project expects these files here:

```text
data/raw/energydata_complete.csv
data/raw/AirQualityUCI.csv
```

The CSV files in the project root are not used by default. The app and pipeline use the copies inside `data/raw/`.

## 2. Loading The CSVs

CSV loading happens in:

```text
src/data_loader.py
```

### Energy Dataset

Function:

```python
load_energy_dataset(path)
```

What it does:

1. Reads `energydata_complete.csv`.
2. Converts the `date` column into a real timestamp.
3. Drops the original `date` column.
4. Sets timestamp as the dataframe index.
5. Sorts rows by time.
6. Uses `Appliances` as the target column.

The returned dataset dictionary contains:

```python
{
    "name": "energy",
    "df": df,
    "target": "Appliances",
    "freq_hint": "10min",
    "path": path,
}
```

### Air Quality Dataset

Function:

```python
load_airquality_dataset(path)
```

What it does:

1. Reads `AirQualityUCI.csv` using semicolon separators.
2. Uses comma decimals, because the file stores numbers like European decimals.
3. Treats `-200` as missing data.
4. Combines `Date` and `Time` into one timestamp.
5. Drops bad timestamp rows.
6. Sets timestamp as the dataframe index.
7. Converts remaining columns to numeric values.
8. Uses `CO(GT)` as the target column.

The returned dataset dictionary contains:

```python
{
    "name": "airquality",
    "df": df,
    "target": "CO(GT)",
    "freq_hint": "1h",
    "path": path,
}
```

## 3. Preprocessing

Preprocessing happens in:

```text
src/preprocessing.py
```

Main function:

```python
preprocess_dataset(dataset, target_col=None)
```

Important point: the pipeline mainly uses one target column from each dataset.

For energy:

```text
target = Appliances
```

For air quality:

```text
target = CO(GT)
```

The target series is cleaned using:

1. Linear interpolation for short missing gaps.
2. Forward fill.
3. Backward fill.
4. Drop rows where the target is still missing.

Then the cleaned full datasets are saved to:

```text
data/processed/energy_clean.csv
data/processed/airquality_clean.csv
```

## 4. Window Generation

Window generation happens in:

```text
src/windowing.py
```

Main function:

```python
generate_windows_for_dataset(preprocessed, window_size, stride)
```

The cleaned target series is sliced into many smaller time-series windows.

Default values from `src/config.py`:

```python
WINDOW_SIZE = 168
STRIDE = 48
```

This means the project does not train on only one full energy series and one full air-quality series. Instead, it turns each long target series into many smaller forecasting examples.

Each window looks like this:

```python
{
    "values": window_values,
    "start_idx": start,
    "start_ts": timestamp,
    "length": 168,
    "source": "energy" or "airquality",
    "is_real": True,
}
```

## 5. Synthetic Data

Synthetic data generation happens in:

```text
src/synthetic_generator.py
```

Main function:

```python
generate_synthetic_dataset(n_series)
```

Default value from `src/config.py`:

```python
N_SYNTHETIC = 50
```

This creates artificial time series with random:

1. Trend.
2. Seasonality.
3. Noise.
4. Base level.

These synthetic series are added to the real windows before benchmarking.

## 6. Meta-Feature Extraction

Meta-feature extraction happens in:

```text
src/meta_features.py
```

Main function:

```python
extract_meta_features(values)
```

It extracts 26 features from each time-series window, such as:

```text
length
mean
median
variance
std
skewness
kurtosis
entropy
acf_lag1
acf_lag2
trend_strength
trend_slope
seasonality_strength
adf_pvalue
is_stationary
dominant_freq_idx
dominant_freq_mag
complexity
nonlinearity
```

These features describe the shape and behavior of the time series.

## 7. Benchmarking: Where The Forecasting Models Are Trained

Benchmarking starts from the Streamlit training page in:

```text
app.py
```

The important call is:

```python
benchmarked = run_benchmarks(
    all_instances,
    enabled_models=enabled_models,
    progress_callback=bm_callback,
)
```

This calls:

```text
src/benchmarking.py
```

Main function:

```python
run_benchmarks(instances, enabled_models)
```

Inside `run_benchmarks`, every time-series window is passed into:

```python
benchmark_instance(inst["values"], enabled_models)
```

The actual training of the forecasting models happens inside:

```python
benchmark_instance(values, enabled_models)
```

The key lines are:

```python
for fc in forecasters:
    fc.fit(train)
    preds = fc.predict(len(test))
```

For each window:

1. The window is split into train and test parts.
2. Each forecasting algorithm is trained using `fc.fit(train)`.
3. Each algorithm predicts the test horizon.
4. MAE, RMSE, and MAPE are calculated.
5. The algorithm with the lowest RMSE becomes the `best_model` for that window.

The forecasting model classes are in:

```text
src/forecasting_models.py
```

The available forecasters are:

```text
LinearRegression
ARIMA
RandomForest
XGBoost
```

Important: these forecasting models are temporary during benchmarking. They are trained to score each window, but they are not saved as final models.

## 8. Meta-Dataset Creation

Meta-dataset creation happens in:

```text
src/meta_dataset_builder.py
```

Main function:

```python
build_meta_dataset(benchmarked_instances)
```

For each benchmarked window, it combines:

```text
meta-features + benchmark scores + best_model label
```

It saves:

```text
outputs/tables/meta_dataset.csv
outputs/tables/benchmark_results.csv
outputs/artifacts/feature_list.json
```

The meta-dataset structure is:

```text
one row = one time-series window
feature columns = statistical/meta features
label column = best_model
```

Example idea:

```text
length, mean, variance, acf_lag1, trend_strength, ..., best_model
168,    53.2, 120.5,   0.82,     0.41,          ..., RandomForest
```

## 9. Meta-Learner Training: The Saved Model

Meta-learner training happens after benchmarking.

It starts in:

```text
app.py
```

The important call is:

```python
eval_result = train_meta_learner(meta_df)
```

The function is implemented in:

```text
src/meta_learner.py
```

Main function:

```python
train_meta_learner(meta_df)
```

This is the model that is actually saved.

It learns this mapping:

```text
time-series meta-features -> best forecasting algorithm
```

It tries these classifiers:

```text
RandomForestClassifier
DecisionTreeClassifier
LogisticRegression
XGBoostClassifier, if available
```

Then it saves the final artifacts:

```text
models/meta_classifier.joblib
outputs/artifacts/feature_scaler.joblib
outputs/artifacts/label_encoder.joblib
outputs/tables/evaluation_report.json
```

## 10. Important Difference

There are two types of training in this project.

### A. Forecasting Model Training During Benchmarking

This happens in:

```text
src/benchmarking.py
src/forecasting_models.py
```

Purpose:

```text
Find which forecasting model performs best on each window.
```

Saved?

```text
No. These models are temporary.
```

### B. Meta-Learner Training

This happens in:

```text
src/meta_learner.py
```

Purpose:

```text
Train a classifier to predict the best forecasting model for future datasets.
```

Saved?

```text
Yes. The saved model is models/meta_classifier.joblib.
```

## 11. Upload And Recommend Workflow

After training, the app can recommend an algorithm for a new uploaded CSV.

This happens in:

```text
src/inference.py
```

Workflow:

1. User uploads a CSV.
2. User selects timestamp column and target column.
3. The target column is cleaned.
4. The same 26 meta-features are extracted.
5. The saved scaler transforms the features.
6. The saved meta-classifier predicts the best algorithm.
7. Optionally, the recommended forecasting model is trained on the uploaded series and used to show a forecast.

## 12. Current Files In This Workspace

The current workspace already has processed files:

```text
data/processed/energy_clean.csv
data/processed/airquality_clean.csv
```

It also already has saved model artifacts:

```text
models/meta_classifier.joblib
outputs/artifacts/feature_scaler.joblib
outputs/artifacts/label_encoder.joblib
outputs/artifacts/feature_list.json
outputs/tables/meta_dataset.csv
outputs/tables/benchmark_results.csv
outputs/tables/evaluation_report.json
```

From the current saved `meta_dataset.csv`, the existing run appears to contain:

```text
30 rows
source = energy only
best_model values = RandomForest and LinearRegression
```

That means the current saved output looks like a smaller/custom training run, not a full default run with both real datasets, synthetic data, ARIMA, and XGBoost.

## Short Summary

The two hardcoded CSVs are loaded from `data/raw/`, cleaned, and converted into target time series. Those target series are sliced into windows. Each window is benchmarked by temporarily training forecasting models on it. The best forecasting model per window becomes the label. Then a meta-classifier is trained on the window features to predict which forecasting algorithm should be used for future uploaded datasets.
