"""
benchmarking.py — Benchmark forecasting algorithms across all instances.

Parallelisation strategy (two-pass):
  Pass 1 — fast CPU models (LinearRegression, ARIMA, RandomForest)
            → joblib.Parallel across all CPU cores, one job per instance
  Pass 2 — slow / GPU models (CNNBiLSTM, Prophet)
            → sequential in the main process to avoid MPS / Stan conflicts

Results from both passes are merged per instance before saving.
"""

import numpy as np
import warnings
import joblib as _joblib
from joblib import Parallel, delayed
from collections import Counter

# return_as="generator_unordered" requires joblib >= 1.2
_JOBLIB_VERSION = tuple(int(x) for x in _joblib.__version__.split(".")[:2])
_HAS_GENERATOR  = _JOBLIB_VERSION >= (1, 2)

from src.utils import mae, rmse, mape, logger, save_joblib
from src.forecasting_models import get_forecasters
from src import config

warnings.filterwarnings("ignore")

# Models that are safe to run in parallel worker processes
_PARALLEL_SAFE = {
    "SeasonalNaive", "LinearRegression", "ARIMA", "RandomForest",
    "GradientBoosting", "ExponentialSmoothing", "Theta", "HybridARIMA_RF",
    "Ensemble",
}
# Models that must stay in the main process (GPU / external processes)
_SEQUENTIAL_ONLY = {"CNNBiLSTM"}


# ── Single-instance helpers ───────────────────────────────────────────────────

def _split(values: np.ndarray, horizon: int, test_frac: float):
    n         = len(values)
    test_size = max(1, min(horizon, int(n * test_frac)))
    return values[: n - test_size], values[n - test_size:]


def _run_one_model(fc, train: np.ndarray, test: np.ndarray) -> tuple:
    """Fit one forecaster and return (name, preds, score_dict)."""
    try:
        fc.fit(train)
        preds = fc.predict(len(test))
        scores = {
            "mae":  mae(test, preds),
            "rmse": rmse(test, preds),
            "mape": mape(test, preds),
        }
    except Exception:
        preds  = np.full(len(test), np.nan)
        scores = {"mae": np.nan, "rmse": np.nan, "mape": np.nan}
    return fc.name, preds, scores


# ── Pass 1 — parallel fast models ────────────────────────────────────────────

def _fast_pass_one_instance(
    values: np.ndarray,
    fast_model_names: list[str],
    horizon: int,
    test_frac: float,
) -> dict:
    """
    Worker function: runs only the fast models on a single instance.
    Executed inside a joblib worker process — no TF / MPS / Prophet here.
    """
    import warnings
    warnings.filterwarnings("ignore")

    train, test = _split(values, horizon, test_frac)

    if len(train) < config.N_LAGS + 5:
        return {"train": train, "test": test, "scores": {}, "predictions": {}}

    # Import inside worker so TF is never touched in child processes
    from src.forecasting_models import get_forecasters
    forecasters = [fc for fc in get_forecasters(fast_model_names)]

    scores, predictions = {}, {}
    for fc in forecasters:
        name, preds, sc = _run_one_model(fc, train, test)
        scores[name]      = sc
        predictions[name] = preds

    return {"train": train, "test": test, "scores": scores, "predictions": predictions}


def _fast_pass_indexed(
    idx: int,
    values: np.ndarray,
    fast_model_names: list[str],
    horizon: int,
    test_frac: float,
) -> tuple[int, dict]:
    """Thin wrapper that preserves the original index alongside the result."""
    return idx, _fast_pass_one_instance(values, fast_model_names, horizon, test_frac)


# ── Pass 2 — sequential slow models ──────────────────────────────────────────

def _slow_pass_all_instances(
    instances: list[dict],
    slow_model_names: list[str],
    horizon: int,
    test_frac: float,
    progress_callback=None,
    n_fast_done: int = 0,
    total: int = 0,
) -> list[dict]:
    """
    Run slow models (CNNBiLSTM, Prophet) sequentially in the main process.
    Returns a list of {scores, predictions} dicts aligned with `instances`.
    """
    results = []

    for idx, inst in enumerate(instances):
        _h = inst.get("horizon", horizon)
        train, test = _split(inst["values"], _h, test_frac)
        scores, predictions = {}, {}

        if len(train) >= config.N_LAGS + 5:
            # FIX: instantiate fresh forecasters per instance so TF graphs and
            # other internal state don't accumulate across hundreds of fits.
            forecasters = get_forecasters(slow_model_names)
            for fc in forecasters:
                name, preds, sc = _run_one_model(fc, train, test)
                scores[name]      = sc
                predictions[name] = preds
            del forecasters   # force GC of TF objects

        results.append({"scores": scores, "predictions": predictions})

        if progress_callback:
            progress_callback(n_fast_done + idx + 1, total)

    return results


# ── Public API ────────────────────────────────────────────────────────────────

def run_benchmarks(
    instances: list[dict],
    enabled_models: list | None = None,
    progress_callback=None,
    n_jobs: int = -1,
) -> list[dict]:
    """
    Benchmark all instances using a two-pass parallel strategy.

    Pass 1 — fast models in parallel across CPU cores (joblib loky).
    Pass 2 — slow models sequentially in the main process.
    Results are merged and the predictions archive is saved to disk.
    """
    enabled   = enabled_models or config.ENABLED_MODELS
    fast_names = [m for m in enabled if m in _PARALLEL_SAFE]
    slow_names = [m for m in enabled if m in _SEQUENTIAL_ONLY]

    total     = len(instances)
    n_fast    = len(fast_names)
    n_slow    = len(slow_names)

    logger.info(
        f"Benchmarking {total} instances | "
        f"parallel: {fast_names} | sequential: {slow_names} | "
        f"workers: {n_jobs if n_jobs > 0 else 'all cores'}"
    )

    # ── Pass 1: fast models in parallel ──────────────────────────────────────
    fast_results: list[dict] = []
    if fast_names:
        logger.info(f"Pass 1 — parallel ({len(fast_names)} models × {total} instances)…")

        # Scale Pass 1 progress to 70% of the bar when slow models follow, else 100%
        _p1_share = 0.7 if slow_names else 1.0

        if _HAS_GENERATOR and progress_callback:
            _ordered = [None] * total
            _gen = Parallel(
                n_jobs=n_jobs, backend="loky", verbose=0,
                return_as="generator_unordered",
            )(
                delayed(_fast_pass_indexed)(
                    idx, inst["values"], fast_names,
                    inst.get("horizon", config.HORIZON), config.TEST_FRAC
                )
                for idx, inst in enumerate(instances)
            )
            for _done, (orig_idx, result) in enumerate(_gen, 1):
                _ordered[orig_idx] = result
                progress_callback(int(_done * _p1_share), total)
            fast_results = _ordered
        else:
            fast_results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
                delayed(_fast_pass_one_instance)(
                    inst["values"], fast_names,
                    inst.get("horizon", config.HORIZON), config.TEST_FRAC
                )
                for inst in instances
            )
            if progress_callback:
                progress_callback(int(total * _p1_share), total)

        logger.info("Pass 1 complete.")
    else:
        fast_results = [
            {"train": _split(inst["values"], inst.get("horizon", config.HORIZON), config.TEST_FRAC)[0],
             "test":  _split(inst["values"], inst.get("horizon", config.HORIZON), config.TEST_FRAC)[1],
             "scores": {}, "predictions": {}}
            for inst in instances
        ]

    # ── Pass 2: slow models sequentially ─────────────────────────────────────
    slow_results: list[dict] = []
    if slow_names:
        logger.info(f"Pass 2 — sequential ({len(slow_names)} models × {total} instances)…")

        def _slow_cb(done, ttl):
            # Map slow progress onto the remaining 30% of the bar
            if progress_callback:
                fast_done = int(ttl * 0.7) if fast_names else 0
                progress_callback(fast_done + int((done / ttl) * (ttl - fast_done)), ttl)

        slow_results = _slow_pass_all_instances(
            instances, slow_names, config.HORIZON, config.TEST_FRAC,  # horizon overridden per-inst inside
            progress_callback=_slow_cb if progress_callback else None,
            n_fast_done=int(total * 0.7) if fast_names else 0,
            total=total,
        )
        logger.info("Pass 2 complete.")
    else:
        slow_results = [{"scores": {}, "predictions": {}} for _ in instances]

    # ── Merge and build output ────────────────────────────────────────────────
    benchmarked_instances = []
    pred_archive: dict[int, dict] = {}

    for idx, inst in enumerate(instances):
        fr = fast_results[idx]
        sr = slow_results[idx]

        merged_scores      = {**fr["scores"],      **sr["scores"]}
        merged_predictions = {**fr.get("predictions", {}), **sr["predictions"]}
        train = fr.get("train", np.array([]))
        test  = fr.get("test",  np.array([]))

        valid      = {k: v["rmse"] for k, v in merged_scores.items()
                      if not np.isnan(v.get("rmse", np.nan))}
        best_model = min(valid, key=valid.get) if valid else None

        augmented = {
            **inst,
            "train":       train,
            "test":        test,
            "scores":      merged_scores,
            "predictions": merged_predictions,
            "best_model":  best_model,
        }
        benchmarked_instances.append(augmented)

        pred_archive[idx] = {
            "source":      inst.get("source", "unknown"),
            "is_real":     inst.get("is_real", True),
            "best_model":  best_model,
            "train":       train,
            "test":        test,
            "predictions": merged_predictions,
            "scores":      merged_scores,
        }

    # ── Save predictions archive ──────────────────────────────────────────────
    save_joblib(pred_archive, config.PREDICTIONS_PATH)
    logger.info(
        f"Saved predictions archive ({len(pred_archive)} instances) "
        f"→ {config.PREDICTIONS_PATH}"
    )

    winners = [r["best_model"] for r in benchmarked_instances if r.get("best_model")]
    logger.info(f"Model win distribution: {dict(Counter(winners))}")

    if progress_callback:
        progress_callback(total, total)

    return benchmarked_instances
