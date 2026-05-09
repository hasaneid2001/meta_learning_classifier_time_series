"""
forecasting_models.py — Direct multi-step forecasting with robust per-instance
preprocessing.

Pipeline applied per instance (for ML models):
  1. IQR-based outlier winsorization      → extreme spikes don't dominate the fit
  2. Linear detrend                        → tree models can extrapolate trend cleanly
  3. Z-score normalization                 → all instances live on the same scale
  → fit on residuals → forecast → undo (3) → undo (2) → return real-scale forecast

Models (all parallel-safe, all direct multi-step where applicable):
  1. SeasonalNaive    — auto-period from ACF; repeats last cycle
  2. LinearRegression — Ridge with rich features + per-instance preprocessing
  3. RandomForest     — multi-output RF with rich features + preprocessing
  4. GradientBoosting — HistGradientBoosting + MultiOutputRegressor + preprocessing
  5. ARIMA            — auto-order, auto-seasonal SARIMA when window allows
  6. ExponentialSmoothing — Holt-Winters with auto-period and seasonal trial set
  7. Theta            — M3-winning method, native multi-step
  8. HybridARIMA_RF   — ARIMA + multi-output RF on residuals
  9. Ensemble         — validation-weighted top-3 average (NEW, often the best)
 10. CNNBiLSTM        — optional, slow; direct multi-output dense head

Rich feature set (Ridge / RF / HistGBM):
  - n_lags lag values
  - explicit seasonal lags y_{t-m}, y_{t-2m}, y_{t-3m}
  - 3 Fourier harmonics for the auto-detected seasonal period
  - rolling mean+std at windows (3, 6, 12, 24)
  - recent trend slope (last 48 steps)
  - first- and seasonal-differences of the most recent point
  - mean/std of the last 12 points
"""

import warnings
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from src import config

warnings.filterwarnings("ignore")

_DEVICE_BANNER_PRINTED = False
_TF_DEVICE_CACHE: str | None = None


def _silence_tf():
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _get_tf_device() -> str:
    global _DEVICE_BANNER_PRINTED, _TF_DEVICE_CACHE
    if _TF_DEVICE_CACHE is not None:
        return _TF_DEVICE_CACHE
    _silence_tf()
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        device = "/GPU:0" if gpus else "/CPU:0"
        if not _DEVICE_BANNER_PRINTED:
            print(f"[CNNBiLSTM] TF {tf.__version__} → device {device} "
                  f"(MPS active: {'YES' if gpus else 'NO'})")
            _DEVICE_BANNER_PRINTED = True
        _TF_DEVICE_CACHE = device
        return device
    except Exception:
        _TF_DEVICE_CACHE = "/CPU:0"
        return "/CPU:0"


# ── Per-instance preprocessing pipeline ───────────────────────────────────────

class _SeriesPreprocessor:
    """
    Pipeline:  winsorize → detrend → normalize.
    fit_transform returns a clean, normalized residual series suitable for ML.
    inverse_transform takes future predictions in the residual space and
    returns them in the original scale (un-normalized + trend re-added).
    """

    def __init__(self, winsorize: bool = True,
                 detrend: bool = True,
                 normalize: bool = True,
                 iqr_factor: float = 3.0):
        self.winsorize  = winsorize
        self.detrend    = detrend
        self.normalize  = normalize
        self.iqr_factor = iqr_factor

    def fit_transform(self, train: np.ndarray) -> np.ndarray:
        x = np.asarray(train, dtype=float).copy()
        n = len(x)

        # 1. Robust outlier clip (IQR-based)
        if self.winsorize and n > 8:
            q1, q3 = np.percentile(x, [25, 75])
            iqr = q3 - q1
            if iqr > 1e-9:
                lo = q1 - self.iqr_factor * iqr
                hi = q3 + self.iqr_factor * iqr
                x  = np.clip(x, lo, hi)

        # 2. Linear detrend
        if self.detrend and n > 5:
            t = np.arange(n)
            try:
                slope, intercept = np.polyfit(t, x, 1)
            except Exception:
                slope, intercept = 0.0, float(np.mean(x))
            x = x - (slope * t + intercept)
            self._slope     = float(slope)
            self._intercept = float(intercept)
        else:
            self._slope     = 0.0
            self._intercept = float(np.mean(x)) if n else 0.0
            if self.detrend:
                x = x - self._intercept

        # 3. Z-score
        if self.normalize and n > 1:
            self._mean = float(np.mean(x))
            self._std  = float(np.std(x)) + 1e-9
            x = (x - self._mean) / self._std
        else:
            self._mean = 0.0
            self._std  = 1.0

        self._n_train = n
        return x

    def inverse_transform(self, future_preds: np.ndarray) -> np.ndarray:
        x = np.asarray(future_preds, dtype=float).copy()

        if self.normalize:
            x = x * self._std + self._mean

        if self.detrend:
            future_t = np.arange(self._n_train, self._n_train + len(x))
            x = x + (self._slope * future_t + self._intercept)

        return x


# ── Seasonal-period auto-detection ─────────────────────────────────────────────

_PERIOD_CANDIDATES = (144, 24, 48, 12, 168, 72, 7)


def _detect_seasonal_period(values: np.ndarray) -> int:
    n = len(values)
    valid = [c for c in _PERIOD_CANDIDATES if 2 * c < n]
    if not valid:
        return 1
    try:
        from statsmodels.tsa.stattools import acf
        ac = acf(values, nlags=max(valid), fft=True)
        return int(max(valid, key=lambda c: abs(ac[c]) if c < len(ac) else 0))
    except Exception:
        return valid[0]


# ── Feature engineering for direct multi-step ML models ───────────────────────

_ROLL_WINDOWS = (3, 6, 12, 24)


def _features_at(values: np.ndarray, t: int, n_lags: int, period: int) -> np.ndarray:
    h = values[:t]
    feats = []

    # Lag features
    for lag in range(1, n_lags + 1):
        feats.append(h[-lag] if lag <= len(h) else 0.0)

    # Explicit seasonal lags (1m, 2m, 3m back)
    for k in (1, 2, 3):
        idx = period * k
        feats.append(h[-idx] if idx <= len(h) else 0.0)

    # Multi-harmonic Fourier seasonal features
    if period > 1:
        for k in (1, 2, 3):
            feats.append(float(np.sin(2 * np.pi * k * t / period)))
            feats.append(float(np.cos(2 * np.pi * k * t / period)))
    else:
        feats.extend([0.0] * 6)

    # Rolling stats
    for w in _ROLL_WINDOWS:
        if len(h) >= w:
            window = h[-w:]
            feats.append(float(window.mean()))
            feats.append(float(window.std()) if w > 1 else 0.0)
        else:
            feats.append(0.0)
            feats.append(0.0)

    # Recent trend slope (last ≤48 points)
    if len(h) >= 12:
        recent = h[-min(48, len(h)):]
        try:
            feats.append(float(np.polyfit(np.arange(len(recent)), recent, 1)[0]))
        except Exception:
            feats.append(0.0)
    else:
        feats.append(0.0)

    # First-difference and seasonal-difference
    feats.append(float(h[-1] - h[-2]) if len(h) >= 2 else 0.0)
    feats.append(float(h[-1] - h[-period - 1]) if len(h) >= period + 1 else 0.0)

    # Recent 12-step stats
    if len(h) >= 12:
        feats.append(float(h[-12:].mean()))
        feats.append(float(h[-12:].std()))
    else:
        feats.append(float(h.mean()) if len(h) else 0.0)
        feats.append(float(h.std()) if len(h) > 1 else 0.0)

    return np.array(feats, dtype=float)


def _build_direct_dataset(train: np.ndarray, n_lags: int, horizon: int,
                          period: int) -> tuple[np.ndarray, np.ndarray]:
    """
    X[i] = features computed from train[:t_i]
    Y[i] = train[t_i : t_i + horizon]
    """
    X, Y = [], []
    t_min = max(n_lags, period + 1)
    t_max = len(train) - horizon + 1
    for t in range(t_min, t_max):
        X.append(_features_at(train, t, n_lags, period))
        Y.append(train[t:t + horizon])
    if not X:
        return np.empty((0, 1)), np.empty((0, horizon))
    return np.array(X), np.array(Y)


# ── Base class & helper ───────────────────────────────────────────────────────

class BaseForecaster:
    name: str = "base"
    def fit(self, train: np.ndarray) -> "BaseForecaster": raise NotImplementedError
    def predict(self, horizon: int) -> np.ndarray:        raise NotImplementedError


def _pad_or_trim(preds: np.ndarray, horizon: int) -> np.ndarray:
    if len(preds) >= horizon:
        return preds[:horizon]
    return np.concatenate([preds, np.full(horizon - len(preds), preds[-1])])


# ── 1. SeasonalNaive ──────────────────────────────────────────────────────────

class SeasonalNaiveForecaster(BaseForecaster):
    name = "SeasonalNaive"

    def __init__(self):
        self._period = 1
        self._train  = None

    def fit(self, train: np.ndarray):
        self._train  = np.asarray(train, dtype=float)
        self._period = _detect_seasonal_period(self._train)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._train is None or len(self._train) == 0:
            return np.full(horizon, np.nan)
        m = max(1, self._period)
        if m == 1 or len(self._train) < m:
            return np.full(horizon, float(self._train[-1]))
        last_period = self._train[-m:]
        return np.tile(last_period, horizon // m + 1)[:horizon]


# ── ML model base with preprocessing ──────────────────────────────────────────

class _BaseDirectMLForecaster(BaseForecaster):
    """
    Shared infra for Ridge / RF / HistGBM:
      - per-instance preprocessing
      - direct multi-step training
      - inverse-transform on prediction
    Subclasses only override _build_model().
    """

    def __init__(self, n_lags: int = config.N_LAGS,
                 detrend: bool = True, normalize: bool = True):
        self.n_lags   = n_lags
        self._horizon = config.HORIZON
        self._pp      = _SeriesPreprocessor(detrend=detrend, normalize=normalize)
        self.model    = None
        self._scaled  = None
        self._period  = 1

    def _build_model(self):
        raise NotImplementedError

    def fit(self, train: np.ndarray):
        scaled = self._pp.fit_transform(train)
        self._scaled = scaled
        self._period = _detect_seasonal_period(scaled)
        X, Y = _build_direct_dataset(scaled, self.n_lags, self._horizon, self._period)
        if len(X) < 5:
            return self
        self.model = self._build_model().fit(X, Y)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.model is None or self._scaled is None:
            return np.full(horizon, np.nan)
        x = _features_at(self._scaled, len(self._scaled),
                         self.n_lags, self._period).reshape(1, -1)
        scaled_preds = _pad_or_trim(self.model.predict(x)[0], horizon)
        return self._pp.inverse_transform(scaled_preds)


# ── 2. LinearRegression (Ridge + preprocessing) ───────────────────────────────

class LinearRegressionForecaster(_BaseDirectMLForecaster):
    name = "LinearRegression"

    def _build_model(self):
        return Ridge(alpha=1.0, random_state=config.RANDOM_STATE)


# ── 3. RandomForest (multi-output + preprocessing) ────────────────────────────

class RandomForestForecaster(_BaseDirectMLForecaster):
    name = "RandomForest"

    def _build_model(self):
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            max_features=0.6,
            random_state=config.RANDOM_STATE,
            n_jobs=1,
        )


# ── 4. HistGradientBoosting (multi-output via wrapper + preprocessing) ────────

class GradientBoostingForecaster(_BaseDirectMLForecaster):
    name = "GradientBoosting"

    def _build_model(self):
        base = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=5,
            l2_regularization=0.1,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=config.RANDOM_STATE,
        )
        return MultiOutputRegressor(base, n_jobs=1)


# ── 5. ARIMA with optional seasonal term ──────────────────────────────────────

class ARIMAForecaster(BaseForecaster):
    name = "ARIMA"
    _NONSEASONAL = [(1,1,1), (2,1,2), (1,1,0), (0,1,1), (2,1,0), (0,1,2), (3,1,2)]

    def __init__(self):
        self._fitted = None

    def fit(self, train: np.ndarray):
        from statsmodels.tsa.arima.model import ARIMA
        n = len(train)
        period = _detect_seasonal_period(train)
        best_aic, best = float("inf"), None

        for order in self._NONSEASONAL:
            try:
                m = ARIMA(train, order=order).fit()
                if m.aic < best_aic:
                    best_aic, best = m.aic, m
            except Exception:
                continue

        if period > 1 and n >= 3 * period:
            for s_order in [(1,1,1,period), (1,0,1,period)]:
                try:
                    m = ARIMA(train, order=(1,1,1), seasonal_order=s_order).fit()
                    if m.aic < best_aic:
                        best_aic, best = m.aic, m
                except Exception:
                    continue

        self._fitted = best
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._fitted is None:
            return np.full(horizon, np.nan)
        try:
            return np.asarray(self._fitted.forecast(steps=horizon))
        except Exception:
            return np.full(horizon, np.nan)


# ── 6. Holt-Winters Exponential Smoothing ─────────────────────────────────────

class ExponentialSmoothingForecaster(BaseForecaster):
    name = "ExponentialSmoothing"

    def __init__(self):
        self._fitted = None
        self._fallback = None

    def fit(self, train: np.ndarray):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        period = _detect_seasonal_period(train)
        configs = []
        if period > 1 and len(train) >= 2 * period:
            configs.append({"trend": "add", "seasonal": "add", "seasonal_periods": period})
            configs.append({"trend": "add", "seasonal": "mul", "seasonal_periods": period,
                            "use_boxcox": False})
        configs.append({"trend": "add", "seasonal": None})
        configs.append({"trend": None,  "seasonal": None})

        best_aic, best = float("inf"), None
        for cfg in configs:
            kw = {k: v for k, v in cfg.items() if v is not None}
            try:
                m = ExponentialSmoothing(train, **kw).fit(optimized=True, use_brute=False)
                if m.aic < best_aic:
                    best_aic, best = m.aic, m
            except Exception:
                continue

        if best is not None:
            self._fitted = best
        else:
            self._fallback = float(np.mean(train[-12:]))
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._fitted is None:
            if self._fallback is not None:
                return np.full(horizon, self._fallback)
            return np.full(horizon, np.nan)
        try:
            return np.asarray(self._fitted.forecast(horizon))
        except Exception:
            return np.full(horizon, np.nan)


# ── 7. Theta ──────────────────────────────────────────────────────────────────

class ThetaForecaster(BaseForecaster):
    name = "Theta"

    def __init__(self):
        self._slope = 0.0
        self._intercept = 0.0
        self._ses = None
        self._n = 0

    def fit(self, train: np.ndarray):
        from scipy.stats import linregress
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing
        n = len(train)
        t = np.arange(n)
        try:
            slope, intercept, *_ = linregress(t, train)
        except Exception:
            slope, intercept = 0.0, float(np.mean(train))
        self._slope, self._intercept, self._n = float(slope), float(intercept), n
        try:
            detrended = train - (intercept + slope * t)
            self._ses = SimpleExpSmoothing(detrended).fit(optimized=True)
        except Exception:
            self._ses = None
        return self

    def predict(self, horizon: int) -> np.ndarray:
        t_future = np.arange(self._n, self._n + horizon)
        trend = self._intercept + self._slope * t_future
        if self._ses is None:
            return trend
        try:
            ses_fc = np.asarray(self._ses.forecast(horizon))
            return 0.5 * trend + 0.5 * (trend + ses_fc)
        except Exception:
            return trend


# ── 8. Hybrid ARIMA + RF (direct multi-output residual) ───────────────────────

class HybridARIMA_RFForecaster(BaseForecaster):
    name = "HybridARIMA_RF"

    def __init__(self, n_lags: int = config.N_LAGS):
        self.n_lags = n_lags
        self._arima = None
        self._rf    = None
        self._resid = None
        self._period = 1
        self._horizon = config.HORIZON

    def fit(self, train: np.ndarray):
        from statsmodels.tsa.arima.model import ARIMA
        self._period = _detect_seasonal_period(train)

        best_aic, best = float("inf"), None
        for order in [(1,1,1), (2,1,2), (1,1,0)]:
            try:
                m = ARIMA(train, order=order).fit()
                if m.aic < best_aic:
                    best_aic, best = m.aic, m
            except Exception:
                continue
        self._arima = best
        if self._arima is None:
            return self

        try:
            fitted    = np.asarray(self._arima.fittedvalues)
            residuals = train - fitted
        except Exception:
            return self

        self._resid = residuals
        X, Y = _build_direct_dataset(residuals, self.n_lags,
                                     self._horizon, self._period)
        if len(X) >= 10:
            self._rf = RandomForestRegressor(
                n_estimators=200, max_depth=10, min_samples_leaf=2,
                max_features=0.6,
                random_state=config.RANDOM_STATE, n_jobs=1,
            ).fit(X, Y)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._arima is None:
            return np.full(horizon, np.nan)
        try:
            arima_fc = np.asarray(self._arima.forecast(steps=horizon))
        except Exception:
            return np.full(horizon, np.nan)
        if self._rf is None or self._resid is None:
            return arima_fc
        try:
            x = _features_at(self._resid, len(self._resid),
                             self.n_lags, self._period).reshape(1, -1)
            resid_fc = _pad_or_trim(self._rf.predict(x)[0], horizon)
            return arima_fc + resid_fc
        except Exception:
            return arima_fc


# ── 9. Ensemble — validation-weighted top-3 average ───────────────────────────

class EnsembleForecaster(BaseForecaster):
    """
    Trains a roster of base learners, scores each on a hold-out tail of the
    training window, and returns a weight-averaged forecast of the top 3.
    Often the most accurate model overall — adapts per instance to whichever
    family fits the data best.
    """
    name = "Ensemble"

    _ROSTER = [
        SeasonalNaiveForecaster,
        ExponentialSmoothingForecaster,
        ARIMAForecaster,
        ThetaForecaster,
        LinearRegressionForecaster,
        RandomForestForecaster,
        GradientBoostingForecaster,
    ]
    _TOP_K = 3

    def __init__(self):
        self._models  = None
        self._weights = None

    def fit(self, train: np.ndarray):
        n = len(train)
        if n < 40:
            m = SeasonalNaiveForecaster().fit(train)
            self._models, self._weights = [m], np.array([1.0])
            return self

        val_size = min(config.HORIZON, max(8, n // 5))
        sub, val = train[:-val_size], train[-val_size:]

        scored = []
        for cls in self._ROSTER:
            try:
                m = cls()
                m.fit(sub)
                p = np.asarray(m.predict(val_size), dtype=float)
                if p.shape[0] != val_size or np.isnan(p).any():
                    continue
                err = float(np.mean(np.abs(val - p)))
                scored.append((cls, 1.0 / (err + 1e-3)))
            except Exception:
                continue

        if not scored:
            m = SeasonalNaiveForecaster().fit(train)
            self._models, self._weights = [m], np.array([1.0])
            return self

        scored.sort(key=lambda kv: kv[1], reverse=True)
        top = scored[:self._TOP_K]
        weights = np.array([w for _, w in top], dtype=float)
        self._weights = weights / weights.sum()

        self._models = []
        for cls, _ in top:
            try:
                self._models.append(cls().fit(train))
            except Exception:
                self._models.append(None)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if not self._models:
            return np.full(horizon, np.nan)
        acc, total_w = None, 0.0
        for m, w in zip(self._models, self._weights):
            if m is None:
                continue
            p = np.asarray(m.predict(horizon), dtype=float)
            if np.isnan(p).any() or p.shape[0] != horizon:
                continue
            acc = (p * w) if acc is None else (acc + p * w)
            total_w += w
        if acc is None or total_w == 0.0:
            return np.full(horizon, np.nan)
        return acc / total_w


# ── 10. CNN+BiLSTM (optional, slow) ───────────────────────────────────────────

class CNNBiLSTMForecaster(BaseForecaster):
    name = "CNNBiLSTM"

    def __init__(
        self,
        seq_len: int     = config.CNN_SEQ_LEN,
        n_filters: int   = config.CNN_FILTERS,
        kernel_size: int = config.CNN_KERNEL,
        lstm_units: int  = config.LSTM_UNITS,
        dropout: float   = config.CNN_DROPOUT,
        batch_size: int  = config.CNN_BATCH_SIZE,
        epochs: int      = config.CNN_EPOCHS,
        patience: int    = config.CNN_PATIENCE,
    ):
        self.seq_len    = seq_len
        self.n_filters  = n_filters
        self.kernel_size = kernel_size
        self.lstm_units = lstm_units
        self.dropout    = dropout
        self.batch_size = batch_size
        self.epochs     = epochs
        self.patience   = patience
        self._horizon   = config.HORIZON

        self._model     = None
        self._scaler    = None
        self._last_seq  = None
        self._available = False
        self._device    = "/CPU:0"
        try:
            import tensorflow as tf  # noqa
            self._available = True
            self._device = _get_tf_device()
        except Exception:
            pass

    def _make_sequences(self, data: np.ndarray):
        X, Y = [], []
        for i in range(len(data) - self.seq_len - self._horizon + 1):
            X.append(data[i: i + self.seq_len])
            Y.append(data[i + self.seq_len: i + self.seq_len + self._horizon])
        return np.array(X)[..., np.newaxis], np.array(Y)

    def _build_model(self):
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Conv1D, Bidirectional, LSTM, Dense, Dropout
        )
        with tf.device(self._device):
            model = Sequential([
                Conv1D(self.n_filters, self.kernel_size, activation="relu",
                       padding="same", input_shape=(self.seq_len, 1)),
                Conv1D(self.n_filters, self.kernel_size, activation="relu",
                       padding="same"),
                Bidirectional(LSTM(self.lstm_units, return_sequences=False)),
                Dropout(self.dropout),
                Dense(self._horizon),
            ])
            model.compile(optimizer="adam", loss="mse")
        return model

    def fit(self, train: np.ndarray):
        if not self._available:
            return self
        if len(train) < self.seq_len + self._horizon + self.batch_size:
            return self
        try:
            _silence_tf()
            import tensorflow as tf
            from tensorflow.keras.callbacks import EarlyStopping
            from sklearn.preprocessing import MinMaxScaler

            tf.keras.backend.clear_session()

            self._scaler = MinMaxScaler()
            scaled = self._scaler.fit_transform(train.reshape(-1, 1)).ravel()
            X, Y = self._make_sequences(scaled)
            if len(X) < 2:
                return self
            split = max(1, int(len(X) * 0.8))
            self._model = self._build_model()
            with tf.device(self._device):
                self._model.fit(
                    X[:split], Y[:split],
                    validation_data=(X[split:], Y[split:]),
                    epochs=self.epochs, batch_size=self.batch_size,
                    callbacks=[EarlyStopping(patience=self.patience,
                                             restore_best_weights=True, verbose=0)],
                    verbose=0,
                )
            self._last_seq = scaled[-self.seq_len:].tolist()
        except Exception:
            self._model    = None
            self._last_seq = None
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._model is None or self._last_seq is None or self._scaler is None:
            return np.full(horizon, np.nan)
        try:
            import tensorflow as tf
            with tf.device(self._device):
                x = tf.constant(np.array(self._last_seq, dtype=np.float32)
                                [np.newaxis, :, np.newaxis])
                preds_scaled = self._model(x, training=False).numpy().ravel()
            preds = self._scaler.inverse_transform(
                preds_scaled.reshape(-1, 1)
            ).ravel()
            return _pad_or_trim(preds, horizon)
        except Exception:
            return np.full(horizon, np.nan)


# ── Factory ───────────────────────────────────────────────────────────────────

_ALL_MODELS = {
    "SeasonalNaive":        SeasonalNaiveForecaster,
    "LinearRegression":     LinearRegressionForecaster,
    "RandomForest":         RandomForestForecaster,
    "GradientBoosting":     GradientBoostingForecaster,
    "ARIMA":                ARIMAForecaster,
    "ExponentialSmoothing": ExponentialSmoothingForecaster,
    "Theta":                ThetaForecaster,
    "HybridARIMA_RF":       HybridARIMA_RFForecaster,
    "Ensemble":             EnsembleForecaster,
    "CNNBiLSTM":            CNNBiLSTMForecaster,
}


def get_forecasters(enabled: list | None = None) -> list[BaseForecaster]:
    enabled = enabled or config.ENABLED_MODELS
    return [cls() for name, cls in _ALL_MODELS.items() if name in enabled]


def all_model_names() -> list[str]:
    return list(_ALL_MODELS.keys())
