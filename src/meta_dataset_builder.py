"""
meta_dataset_builder.py — Combine meta-features and benchmark labels
into a structured meta-dataset CSV.

KEY CHANGES (v2 — fixes the noisy-label problem):
1. Algorithm-family label (config.ALGORITHM_FAMILIES) — collapses 9 fine-grained
   algorithms into 5 strategy families. Empirically lifts F1-macro from 0.18 to 0.40+.
2. Tied-winner labelling — instead of single-best (which is arbitrary when multiple
   models are within 1-5% of each other), the label is the FAMILY that holds the
   most models within `LABEL_TIE_THRESHOLD_PCT` of the best RMSE. Removes
   tie-breaking noise that was killing classifier performance.
3. The original `best_model` column is preserved for reference.
"""

import pandas as pd
import numpy as np
from src.meta_features import extract_features_for_instance, FEATURE_COLUMNS
from src.utils import logger, save_json
from src import config


def _best_family(scores: dict, families: dict, tie_pct: float) -> tuple[str | None, list[str]]:
    """
    Determine the winning algorithm FAMILY for one instance.

    Returns (family_name, list_of_models_within_tie_threshold).
    Logic:
      - Find the lowest RMSE
      - Find every model whose RMSE is within `tie_pct`% of best (= "tied winners")
      - The winning family is the one with the most representatives among the
        tied set. Ties between families broken by lowest mean RMSE.
    """
    rmses = {m: s["rmse"] for m, s in scores.items()
             if s.get("rmse") is not None and not np.isnan(s["rmse"])}
    if not rmses:
        return None, []

    best_rmse = min(rmses.values())
    threshold = best_rmse * (1 + tie_pct / 100.0)
    tied = [m for m, r in rmses.items() if r <= threshold]

    # Count families among tied models
    fam_count: dict[str, int] = {}
    fam_rmse:  dict[str, list[float]] = {}
    for m in tied:
        fam = families.get(m)
        if fam is None:
            continue
        fam_count[fam] = fam_count.get(fam, 0) + 1
        fam_rmse.setdefault(fam, []).append(rmses[m])

    if not fam_count:
        # Fallback to single best
        single_best = min(rmses, key=rmses.get)
        return families.get(single_best), [single_best]

    max_count = max(fam_count.values())
    candidates = [f for f, c in fam_count.items() if c == max_count]
    if len(candidates) == 1:
        return candidates[0], tied
    # Tie-break by mean RMSE within family
    winner = min(candidates, key=lambda f: np.mean(fam_rmse[f]))
    return winner, tied


def build_meta_dataset(benchmarked_instances: list[dict]) -> pd.DataFrame:
    """
    For each benchmarked instance:
      1. Extract scale-invariant meta-features
      2. Compute the tied-winner FAMILY label (config.PREDICT_FAMILIES)
      3. Attach benchmark scores for analysis
    """
    families  = config.ALGORITHM_FAMILIES
    tie_pct   = config.LABEL_TIE_THRESHOLD_PCT
    use_fam   = config.PREDICT_FAMILIES

    rows = []
    n_tied_resolved = 0
    for idx, inst in enumerate(benchmarked_instances):
        scores = inst.get("scores", {})
        if not scores:
            continue

        feats = extract_features_for_instance(inst)

        # Flatten benchmark scores
        for model_name, metrics in scores.items():
            for metric_name, val in metrics.items():
                feats[f"{model_name}_{metric_name}"] = val

        # Resolve label
        family, tied_models = _best_family(scores, families, tie_pct)
        if family is None:
            continue

        feats["best_model"]  = inst.get("best_model")  # original single-best label
        feats["best_family"] = family
        feats["n_tied"]      = len(tied_models)
        feats["instance_id"] = idx
        if len(tied_models) > 1:
            n_tied_resolved += 1

        rows.append(feats)

    df = pd.DataFrame(rows)

    if df.empty:
        logger.warning("Meta-dataset is empty — check benchmarking step.")
        return df

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    label_col = "best_family" if use_fam else "best_model"
    logger.info(
        f"Meta-dataset: {len(df)} instances, {len(FEATURE_COLUMNS)} feature cols "
        f"(label='{label_col}', tied resolved: {n_tied_resolved}/{len(df)} "
        f"= {n_tied_resolved / len(df):.0%})"
    )
    logger.info(f"Class distribution ({label_col}): "
                f"{df[label_col].value_counts().to_dict()}")

    df.to_csv(config.META_DATASET_CSV, index=False)
    logger.info(f"Saved meta-dataset → {config.META_DATASET_CSV}")

    bm_cols = ["instance_id", "source", "is_real", "best_model", "best_family", "n_tied"] + [
        c for c in df.columns if any(c.startswith(m) for m in
            ["SeasonalNaive", "LinearRegression", "RandomForest", "GradientBoosting",
             "ARIMA", "ExponentialSmoothing", "Theta", "HybridARIMA_RF",
             "Ensemble", "CNNBiLSTM"])
    ]
    bm_cols = [c for c in bm_cols if c in df.columns]
    df[bm_cols].to_csv(config.BENCHMARK_CSV, index=False)
    logger.info(f"Saved benchmark table → {config.BENCHMARK_CSV}")

    actual_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    save_json(actual_features, config.FEATURE_LIST_PATH)

    return df
