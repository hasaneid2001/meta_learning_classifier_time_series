"""
meta_learner.py — Train and save a supervised classifier that predicts
the best forecasting algorithm from meta-features.

Enhancements over the original 4-classifier baseline:
 - Expanded candidate pool: RandomForest, ExtraTrees, HistGradientBoosting,
   GradientBoosting, DecisionTree, LogisticRegression, KNN, calibrated SVC,
   MLP, and a Stacking ensemble that combines the strongest base learners.
 - Two-stage feature selection: VarianceThreshold → mutual_info_classif top-K.
 - RandomizedSearchCV hyperparameter tuning for the top-3 CV candidates
   (much wider search space than the original RF-only GridSearchCV).
 - Probability calibration (CalibratedClassifierCV) on the final winner so
   downstream confidence scores are meaningful.
 - F1-macro CV with class_weight='balanced' everywhere imbalance bites.
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GroupKFold,
    cross_val_score, RandomizedSearchCV,
)
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif
from src.utils import save_joblib, save_json, load_json, logger
from src import config

warnings.filterwarnings("ignore")


# ── Feature selection ────────────────────────────────────────────────────────

def _select_features(
    X: np.ndarray, y: np.ndarray, feature_cols: list, top_k: int = 40
) -> tuple[np.ndarray, list, VarianceThreshold, SelectKBest | None]:
    """Variance filter → mutual-info top-K selector."""
    var_sel = VarianceThreshold(threshold=1e-6)
    X_v = var_sel.fit_transform(X)
    cols_v = [c for c, keep in zip(feature_cols, var_sel.get_support()) if keep]

    if X_v.shape[1] <= top_k:
        return X_v, cols_v, var_sel, None

    mi_sel = SelectKBest(mutual_info_classif, k=top_k)
    X_mi = mi_sel.fit_transform(X_v, y)
    cols_mi = [c for c, keep in zip(cols_v, mi_sel.get_support()) if keep]
    return X_mi, cols_mi, var_sel, mi_sel


# ── Candidate pool ───────────────────────────────────────────────────────────

def _build_candidates(rs: int) -> dict:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=rs, n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=rs, n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=None,
            l2_regularization=0.1, random_state=rs,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=rs,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=rs,
        ),
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=4000, class_weight="balanced",
            solver="lbfgs", random_state=rs,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "SVC_RBF": SVC(
            C=2.0, kernel="rbf", gamma="scale",
            class_weight="balanced", probability=True, random_state=rs,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu",
            alpha=1e-3, max_iter=500, early_stopping=True,
            random_state=rs,
        ),
    }


# ── RandomizedSearch spaces (only for top contenders) ────────────────────────

_SEARCH_SPACES = {
    "RandomForest": {
        "n_estimators":     [200, 400, 600, 800],
        "max_depth":        [None, 10, 20, 40],
        "min_samples_leaf": [1, 2, 4],
        "max_features":     ["sqrt", "log2", 0.5],
    },
    "ExtraTrees": {
        "n_estimators":     [300, 500, 800],
        "max_depth":        [None, 15, 30],
        "min_samples_leaf": [1, 2, 4],
        "max_features":     ["sqrt", "log2", 0.5],
    },
    "HistGradientBoosting": {
        "max_iter":            [200, 400, 600],
        "learning_rate":       [0.03, 0.05, 0.1],
        "max_depth":           [None, 6, 10],
        "l2_regularization":   [0.0, 0.1, 1.0],
        "min_samples_leaf":    [10, 20, 40],
    },
    "GradientBoosting": {
        "n_estimators":  [150, 250, 400],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth":     [3, 4, 5],
        "subsample":     [0.7, 0.85, 1.0],
    },
    "SVC_RBF": {
        "C":     [0.5, 1.0, 2.0, 5.0, 10.0],
        "gamma": ["scale", "auto", 0.01, 0.1],
    },
    "MLP": {
        "hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
        "alpha":              [1e-4, 1e-3, 1e-2],
        "learning_rate_init": [1e-3, 5e-4],
    },
}


def _tune(name: str, base_clf, X_tr, y_tr, cv, rs: int):
    space = _SEARCH_SPACES.get(name)
    if space is None or len(X_tr) < 30:
        base_clf.fit(X_tr, y_tr)
        return base_clf, {}
    n_iter = min(20, int(np.prod([len(v) for v in space.values()])))
    rsearch = RandomizedSearchCV(
        base_clf, space, n_iter=n_iter, cv=cv,
        scoring="f1_macro", n_jobs=-1, random_state=rs,
    )
    try:
        rsearch.fit(X_tr, y_tr)
        return rsearch.best_estimator_, rsearch.best_params_
    except Exception as e:
        logger.warning(f"RandomizedSearch failed for {name}: {e}")
        base_clf.fit(X_tr, y_tr)
        return base_clf, {}


def train_meta_learner(meta_df: pd.DataFrame) -> dict:
    """
    Train an enhanced pool of meta-classifiers, tune the top contenders,
    pick the best by stratified CV F1-macro, calibrate, and save.
    """
    feature_cols = load_json(config.FEATURE_LIST_PATH)
    rs = config.RANDOM_STATE

    label_col = "best_family" if (
        getattr(config, "PREDICT_FAMILIES", True) and "best_family" in meta_df.columns
    ) else "best_model"
    logger.info(f"Training meta-learner with label='{label_col}'")

    X = meta_df[feature_cols].copy()
    y = meta_df[label_col].copy()
    sources = meta_df["source"].values if "source" in meta_df.columns else None
    mask = X.notna().all(axis=1) & y.notna()
    X     = X[mask].values
    y     = y[mask].values
    sources = sources[mask] if sources is not None else None
    if len(X) < 20:
        raise ValueError("Too few meta-instances to train (need ≥20).")

    logger.info(f"Meta-dataset: {len(X)} instances, {X.shape[1]} features")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        logger.info(f"  Class '{u}': {c} instances ({c/len(y):.1%})")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    # Select features on UNSCALED X first (so the saved scaler matches the
    # saved feature list 1-to-1 — required by inference.predict_best_algorithm).
    X_pre, selected_cols, var_sel, mi_sel = _select_features(
        X, y_enc, feature_cols, top_k=min(40, X.shape[1])
    )
    logger.info(f"Features after selection: {len(selected_cols)}/{len(feature_cols)}")

    scaler = StandardScaler()
    X_sel  = scaler.fit_transform(X_pre)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y_enc, test_size=config.META_TEST_SIZE,
        random_state=rs, stratify=y_enc,
    )

    n_splits = max(2, min(config.META_CV_FOLDS, int(np.min(counts))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)

    candidates = _build_candidates(rs)

    # ── Stage 1: rank by CV F1-macro on training fold ────────────────────────
    cv_scores: dict[str, float] = {}
    for name, clf in candidates.items():
        try:
            sc = cross_val_score(clf, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
            cv_scores[name] = float(sc.mean())
            logger.info(f"CV F1-macro [{name}]: {sc.mean():.3f} ± {sc.std():.3f}")
        except Exception as e:
            cv_scores[name] = 0.0
            logger.warning(f"CV failed for {name}: {e}")

    # ── Stage 2: tune top-3 ──────────────────────────────────────────────────
    top3 = sorted(cv_scores, key=cv_scores.get, reverse=True)[:3]
    tuned: dict[str, tuple[object, float, dict]] = {}
    for name in top3:
        logger.info(f"Tuning {name}…")
        est, params = _tune(name, candidates[name], X_tr, y_tr, cv, rs)
        try:
            sc = cross_val_score(est, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1).mean()
        except Exception:
            sc = cv_scores[name]
        tuned[name] = (est, float(sc), params)
        logger.info(f"  tuned CV F1-macro: {sc:.3f}  params={params}")

    # ── Stage 3: stacking ensemble of the top-3 tuned learners ───────────────
    try:
        stack = StackingClassifier(
            estimators=[(n, tuned[n][0]) for n in top3],
            final_estimator=LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=rs
            ),
            cv=cv, n_jobs=-1, passthrough=False,
        )
        stack_cv = cross_val_score(stack, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1).mean()
        logger.info(f"Stacking CV F1-macro: {stack_cv:.3f}")
        tuned["Stacking"] = (stack, float(stack_cv), {"base": top3})
    except Exception as e:
        logger.warning(f"Stacking failed: {e}")

    # ── Pick winner ──────────────────────────────────────────────────────────
    best_name = max(tuned, key=lambda n: tuned[n][1])
    best_clf, best_cv, best_params = tuned[best_name]
    logger.info(f"Winner: {best_name} (CV F1-macro={best_cv:.3f})")

    best_clf.fit(X_tr, y_tr)

    # ── Probability calibration (skip if winner already calibrated) ──────────
    final_clf = best_clf
    if not isinstance(best_clf, CalibratedClassifierCV) and len(X_tr) >= 30:
        try:
            cal = CalibratedClassifierCV(best_clf, method="isotonic", cv="prefit")
            # prefit needs a held-out set; use a slim split off X_tr
            from sklearn.model_selection import train_test_split as _tts
            X_fit, X_cal, y_fit, y_cal = _tts(
                X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=rs
            )
            best_clf.fit(X_fit, y_fit)
            cal.fit(X_cal, y_cal)
            final_clf = cal
        except Exception as e:
            logger.warning(f"Calibration skipped: {e}")
            best_clf.fit(X_tr, y_tr)
            final_clf = best_clf

    # ── Test-set evaluation ──────────────────────────────────────────────────
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report,
    )
    y_pred  = final_clf.predict(X_te)
    classes = le.classes_

    all_cv = {**{k: round(v, 4) for k, v in cv_scores.items()},
              **{f"{k}_tuned": round(v[1], 4) for k, v in tuned.items()}}

    # ── Grouped CV (HONEST generalisation estimate — by source) ──────────────
    grouped_f1 = None
    if sources is not None and len(np.unique(sources)) >= 3:
        try:
            gkf = GroupKFold(n_splits=min(5, len(np.unique(sources))))
            scores_g = []
            for tr_g, te_g in gkf.split(X_sel, y_enc, groups=sources):
                clf_g = type(best_clf)(**best_clf.get_params()) if not isinstance(best_clf, StackingClassifier) else None
                if clf_g is None:
                    continue
                clf_g.fit(X_sel[tr_g], y_enc[tr_g])
                pr_g = clf_g.predict(X_sel[te_g])
                scores_g.append(f1_score(y_enc[te_g], pr_g, average="macro", zero_division=0))
            if scores_g:
                grouped_f1 = float(np.mean(scores_g))
                logger.info(f"GROUPED-CV F1-macro (by source, realistic): {grouped_f1:.3f}")
        except Exception as e:
            logger.warning(f"Grouped CV failed: {e}")

    eval_result = {
        "label_type":        label_col,           # "best_family" or "best_model"
        "best_classifier":   best_name,
        "best_params":       best_params,
        "cv_scores":         all_cv,
        "cv_metric":         "f1_macro",
        "test_accuracy":     float(accuracy_score(y_te, y_pred)),
        "test_precision":    float(precision_score(y_te, y_pred, average="weighted", zero_division=0)),
        "test_recall":       float(recall_score(y_te, y_pred, average="weighted", zero_division=0)),
        "test_f1":           float(f1_score(y_te, y_pred, average="weighted", zero_division=0)),
        "test_f1_macro":     float(f1_score(y_te, y_pred, average="macro", zero_division=0)),
        "grouped_cv_f1":     grouped_f1,          # generalisation estimate to unseen datasets
        "confusion_matrix":  confusion_matrix(y_te, y_pred).tolist(),
        "class_names":       list(classes),
        "feature_columns":   selected_cols,
        "n_train":           int(len(X_tr)),
        "n_test":            int(len(X_te)),
        "calibrated":        isinstance(final_clf, CalibratedClassifierCV),
    }

    majority_class = int(np.bincount(y_tr).argmax())
    eval_result["baselines"] = {
        "random_choice":   round(1.0 / n_classes, 4),
        "majority_always": round(float(accuracy_score(y_te, np.full(len(y_te), majority_class))), 4),
        "meta_learner":    round(eval_result["test_accuracy"], 4),
    }

    # Feature importance (only if base estimator exposes it)
    base_for_imp = best_clf
    if isinstance(final_clf, CalibratedClassifierCV):
        base_for_imp = best_clf
    if hasattr(base_for_imp, "feature_importances_"):
        importances = base_for_imp.feature_importances_
        fi = dict(zip(selected_cols, [round(float(v), 6) for v in importances]))
        eval_result["feature_importances"] = dict(
            sorted(fi.items(), key=lambda x: x[1], reverse=True)
        )
    else:
        eval_result["feature_importances"] = {}

    report_dict = classification_report(
        y_te, y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    eval_result["per_class_metrics"] = {
        cls: {k: round(v, 4) for k, v in report_dict[cls].items()}
        for cls in classes if cls in report_dict
    }

    save_joblib(final_clf, config.META_MODEL_PATH)
    save_joblib(scaler,    config.SCALER_PATH)
    save_joblib(le,        config.ENCODER_PATH)
    save_json(selected_cols, config.FEATURE_LIST_PATH)
    save_json(eval_result,   config.EVAL_REPORT_PATH)

    logger.info(
        f"Best meta-classifier: {best_name} | "
        f"Acc={eval_result['test_accuracy']:.3f} | "
        f"F1={eval_result['test_f1']:.3f} | "
        f"F1-macro={eval_result['test_f1_macro']:.3f}"
    )
    return eval_result
