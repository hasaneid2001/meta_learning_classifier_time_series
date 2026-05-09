"""
app.py — Streamlit UI for the Supervised Meta-Learning for Algorithm Selection
in Time-Series Prediction (IoT) project.

Run with:
    streamlit run app.py
"""

import os, sys, time, json, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from src import config
from src.utils import check_artifacts_exist, load_json

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Meta-Learning for Time-Series Algorithm Selection",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
PAGES = [
    "🏠 Project Overview",
    "📊 Dataset Explorer",
    "🔧 Training Pipeline",
    "📈 Benchmark Results",
    "🧠 Meta-Learning Results",
    "🔍 Upload & Recommend",
]
page = st.sidebar.radio("Navigation", PAGES)

ARTIFACTS_READY = check_artifacts_exist([
    config.META_MODEL_PATH,
    config.SCALER_PATH,
    config.ENCODER_PATH,
    config.FEATURE_LIST_PATH,
    config.META_DATASET_CSV,
])

# ── Session-state bootstrap ───────────────────────────────────────────────────
# Priority order for restoring training results:
#   1. session_state  — fastest, survives navigation within the same session
#   2. train_snapshot.json — survives browser refresh (written at end of run)
#   3. evaluation_report.json — survives mid-run interruptions (written by
#      train_meta_learner before the snapshot code even runs)
_SNAPSHOT_PATH = os.path.join(config.ARTIFACTS, "train_snapshot.json")


def _load_from_eval_report() -> dict | None:
    """Reconstruct a minimal result dict from the on-disk evaluation report."""
    if not os.path.exists(config.EVAL_REPORT_PATH):
        return None
    try:
        rep = load_json(config.EVAL_REPORT_PATH)
        # Pull win distribution from benchmark CSV if available
        win_dist: dict = {}
        if os.path.exists(config.BENCHMARK_CSV):
            bm = pd.read_csv(config.BENCHMARK_CSV)
            if "best_model" in bm.columns:
                win_dist = bm["best_model"].value_counts().to_dict()

        n_meta = 0
        if os.path.exists(config.META_DATASET_CSV):
            n_meta = len(pd.read_csv(config.META_DATASET_CSV))

        return {
            "trained_at":           rep.get("trained_at", "previous session"),
            "enabled_models":       [],
            "n_total_instances":    "—",
            "n_real_windows":       "—",
            "n_synthetic":          "—",
            "n_meta_instances":     n_meta or "—",
            "best_classifier":      rep.get("best_classifier", "—"),
            "test_accuracy":        rep.get("test_accuracy", 0),
            "test_precision":       rep.get("test_precision", 0),
            "test_recall":          rep.get("test_recall", 0),
            "test_f1":              rep.get("test_f1", 0),
            "n_train":              rep.get("n_train", "—"),
            "n_test":               rep.get("n_test", "—"),
            "win_distribution":     win_dist,
            "preprocessing_reports": [],
            "_restored_from_disk":  True,
        }
    except Exception:
        return None


if "train_result" not in st.session_state:
    restored = None
    # Try snapshot first (most complete), then fall back to eval report
    if os.path.exists(_SNAPSHOT_PATH):
        try:
            restored = load_json(_SNAPSHOT_PATH)
        except Exception:
            pass
    if restored is None:
        restored = _load_from_eval_report()
    st.session_state["train_result"] = restored


def _save_snapshot(result: dict) -> None:
    """Persist a JSON-serialisable result dict to disk."""
    import json as _json
    snapshot = {k: v for k, v in result.items()
                if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
    os.makedirs(os.path.dirname(_SNAPSHOT_PATH), exist_ok=True)
    with open(_SNAPSHOT_PATH, "w") as fh:
        _json.dump(snapshot, fh, indent=2, default=str)


def _render_training_results(r: dict) -> None:
    """Render the full post-training results panel from a saved result dict."""
    import plotly.express as _px

    st.success("✅ Training pipeline completed successfully!")
    if r.get("trained_at"):
        st.caption(f"Last training run: {r['trained_at']}  |  "
                   f"Best model: **{r.get('best_classifier', '—')}**  |  "
                   f"Accuracy: **{r.get('test_accuracy', 0):.1%}**")
    st.markdown("---")
    st.subheader("📋 Training Summary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Instances",  r.get("n_total_instances", "—"))
    c2.metric("Real Windows",     r.get("n_real_windows",    "—"))
    c3.metric("Synthetic",        r.get("n_synthetic",       "—"))
    c4.metric("Meta-Instances",   r.get("n_meta_instances",  "—"))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Meta-Learner",  r.get("best_classifier",              "—"))
    c6.metric("Test Accuracy", f"{r.get('test_accuracy', 0):.1%}")
    c7.metric("Test F1",       f"{r.get('test_f1', 0):.1%}")
    c8.metric("Train Size",    r.get("n_train", "—"))

    # Win-distribution bar chart (rebuilt from stored dict)
    win_dist = r.get("win_distribution", {})
    if win_dist:
        win_df = pd.DataFrame(
            sorted(win_dist.items(), key=lambda x: x[1], reverse=True),
            columns=["Model", "Wins"],
        )
        fig = _px.bar(
            win_df, x="Model", y="Wins", color="Model",
            title="Model Win Distribution",
            color_discrete_sequence=_px.colors.qualitative.Plotly,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Preprocessing reports
    prep_reports = r.get("preprocessing_reports", [])
    if prep_reports:
        st.subheader("🧹 Preprocessing Reports")
        for rep in prep_reports:
            st.markdown(f"**{rep.get('dataset', '').title()}**")
            st.json(rep)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 1 — PROJECT OVERVIEW                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
if page == PAGES[0]:
    st.title("🤖 Supervised Meta-Learning for Algorithm Selection")
    st.subheader("Time-Series Prediction in IoT Contexts")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("Forecasting Algorithms", "6", "benchmarked")
    col2.metric("Meta-Features", "26", "per instance")
    col3.metric("Pipeline Stages", "7", "end-to-end")

    st.markdown("---")

    st.markdown("""
    ### What This Project Does

    This system answers a fundamental question in IoT time-series analytics:

    > **Given a new time-series dataset, which forecasting algorithm should I use?**

    Instead of trial-and-error, we train a **meta-learning classifier** that predicts
    the best algorithm based on the statistical and structural properties of the data.

    ---

    ### Pipeline Overview
    """)

    steps = [
        ("1️⃣", "Load & Preprocess",    "Clean two real IoT CSV datasets"),
        ("2️⃣", "Window Generation",    "Slice datasets into many forecasting instances"),
        ("3️⃣", "Synthetic Enrichment", "Add 100 synthetic series for diversity"),
        ("4️⃣", "Meta-Feature Extraction", "Compute 26 statistical features per instance"),
        ("5️⃣", "Algorithm Benchmarking", "Run 4 forecasters, record RMSE/MAE/MAPE"),
        ("6️⃣", "Meta-Dataset Assembly", "Label each instance with best algorithm"),
        ("7️⃣", "Meta-Learner Training", "Train & evaluate a Random Forest classifier"),
    ]

    for icon, title, desc in steps:
        st.markdown(f"**{icon} {title}** — {desc}")

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate. Start with **Training Pipeline** to train the system.")

    st.markdown("""
    ### Datasets Used
    | Dataset | Target | Frequency |
    |---------|--------|-----------|
    | Appliances Energy Prediction | Appliances energy (Wh) | 10 min |
    | Air Quality UCI | CO concentration | Hourly |

    ### Algorithms Benchmarked
    | Algorithm | Type |
    |-----------|------|
    | Linear Regression | Simple baseline |
    | ARIMA (auto-order) | Statistical |
    | Random Forest (rolling features) | Ensemble ML |
    | Exponential Smoothing (Holt-Winters) | Statistical |
    | Theta | Statistical (M3 winner) |
    | Hybrid ARIMA + RF | Ensemble hybrid |
    | CNN + BiLSTM | Deep learning (optional) |
    """)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 2 — DATASET EXPLORER                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == PAGES[1]:
    st.title("📊 Dataset Explorer")
    st.markdown("Explore any of the supported IoT datasets before training.")
    st.markdown("---")

    from src.data_loader import load_selected_datasets

    _reg = config.DATASET_REGISTRY
    _available = {k: m for k, m in _reg.items() if os.path.exists(m["path"])}

    if not _available:
        st.error("No datasets found in `data/raw/`. Add CSV files and refresh.")
        st.stop()

    _choice_key = st.selectbox(
        "Select dataset",
        list(_available.keys()),
        format_func=lambda k: _reg[k]["label"],
    )
    _meta = _reg[_choice_key]

    # Badge row — dataset info before loading
    _b1, _b2, _b3, _b4 = st.columns(4)
    _b1.metric("Frequency",    _meta["freq_hint"])
    _b2.metric("Target",       _meta["target"])
    _b3.metric("Preset Window", _meta["window"])
    _b4.metric("Preset Horizon", _meta["horizon"])
    st.caption(f"ℹ️ {_meta['note']}")
    st.markdown("---")

    with st.spinner(f"Loading {_meta['label']}…"):
        _loaded = load_selected_datasets([_choice_key])
    if not _loaded:
        st.error("Failed to load dataset.")
        st.stop()

    _ds = _loaded[0]
    _df = _ds["df"]
    _target = _ds["target"]

    st.success(f"Loaded **{len(_df):,}** rows × {_df.shape[1]} columns")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows",       f"{len(_df):,}")
    c2.metric("Columns",    _df.shape[1])
    c3.metric("Time Start", str(_df.index.min())[:10])
    c4.metric("Time End",   str(_df.index.max())[:10])

    st.markdown("#### Raw Data Preview")
    st.dataframe(_df.head(50), use_container_width=True)

    if _target in _df.columns:
        _col_choice = st.selectbox(
            "Column to visualise",
            [_target] + [c for c in _df.columns if c != _target],
        )
        _series_full = _df[_col_choice].dropna()

        # Time-series plot with range slider
        st.markdown(f"#### {_col_choice} over Time")
        _view_n = st.slider("Show last N points", 200, min(10000, len(_series_full)),
                             min(2000, len(_series_full)), step=100)
        _series_view = _series_full.iloc[-_view_n:]
        _fig_ts = go.Figure(go.Scatter(
            x=_series_view.index, y=_series_view.values,
            mode="lines", line=dict(width=1.2, color="#636EFA"), name=_col_choice,
        ))
        _fig_ts.update_layout(
            xaxis_title="Timestamp", yaxis_title=_col_choice,
            height=380, hovermode="x unified", margin=dict(t=30, b=40),
        )
        st.plotly_chart(_fig_ts, use_container_width=True)

        # Distribution
        st.markdown(f"#### Distribution of {_col_choice}")
        _fig_hist = px.histogram(
            _series_full.reset_index(), x=_col_choice, nbins=60,
            color_discrete_sequence=["#636EFA"],
        )
        _fig_hist.update_layout(height=300, margin=dict(t=20, b=30))
        st.plotly_chart(_fig_hist, use_container_width=True)

        # Stats
        with st.expander("📐 Descriptive statistics"):
            st.dataframe(_df.describe().T.round(4), use_container_width=True)

    # Missing values
    st.markdown("#### Missing Values")
    _miss = _df.isna().sum().reset_index()
    _miss.columns = ["Column", "Missing"]
    _miss["Missing %"] = (_miss["Missing"] / len(_df) * 100).round(2)
    _miss = _miss[_miss["Missing"] > 0]
    if _miss.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(_miss, use_container_width=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 3 — TRAINING PIPELINE                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == PAGES[2]:
    st.title("🔧 Training Pipeline")
    st.markdown("Configure and run the full meta-learning training workflow.")
    st.markdown("---")

    # ── Configuration ─────────────────────────────────────────────────────────
    with st.expander("⚙️ Pipeline Configuration", expanded=st.session_state["train_result"] is None):

        # ── Dataset selection ──────────────────────────────────────────────────
        st.markdown("**Select datasets to include in training:**")
        _reg = config.DATASET_REGISTRY
        _ds_cols = st.columns(4)
        _selected_keys: list[str] = []
        for _ci, (_key, _meta) in enumerate(_reg.items()):
            _exists = os.path.exists(_meta["path"])
            _col    = _ds_cols[_ci % 4]
            _label  = _meta["label"]
            _default = _key in ("energy", "airquality") and _exists
            _checked = _col.checkbox(
                _label,
                value=_default,
                disabled=not _exists,
                help=f"{'✅ Found' if _exists else '❌ Not found'}: {_meta['path']}\n\n"
                     f"Target: `{_meta['target']}` · {_meta['freq_hint']}\n{_meta['note']}",
            )
            if _checked and _exists:
                _selected_keys.append(_key)

        if not _selected_keys:
            st.warning("Select at least one dataset above.")
            st.stop()

        st.markdown("---")

        # ── Per-dataset parameters (each CSV has its own config) ───────────────
        st.markdown("**Parameters per dataset:**")
        st.caption("Each dataset uses settings tuned to its own sampling frequency. "
                   "Expand to customise any of them.")

        # Store per-dataset HP overrides in session state so they survive reruns
        if "ds_hp_overrides" not in st.session_state:
            st.session_state["ds_hp_overrides"] = {}

        # Show a summary table first
        _tbl_rows = []
        for _key in _selected_keys:
            _m   = _reg[_key]
            _ov  = st.session_state["ds_hp_overrides"].get(_key, {})
            _tbl_rows.append({
                "Dataset":  _m["label"],
                "Freq":     _m["freq_hint"],
                "Target":   _m["target"],
                "Window":   _ov.get("window", _m["window"]),
                "Stride":   _ov.get("stride", _m["stride"]),
                "Horizon":  _ov.get("horizon", _m["horizon"]),
                "Note":     _m["note"],
            })
        st.dataframe(
            pd.DataFrame(_tbl_rows).set_index("Dataset"),
            use_container_width=True,
        )

        with st.expander("✏️ Customise parameters per dataset"):
            for _key in _selected_keys:
                _m  = _reg[_key]
                _ov = st.session_state["ds_hp_overrides"].get(_key, {})
                st.markdown(f"**{_m['label']}**")
                _cc1, _cc2, _cc3 = st.columns(3)
                _def_w = _ov.get("window", _m["window"])
                _def_s = _ov.get("stride", _m["stride"])
                _def_h = _ov.get("horizon", _m["horizon"])
                _w = _cc1.number_input(f"Window ({_key})",  1, 100000, _def_w, key=f"w_{_key}")
                _s = _cc2.number_input(f"Stride ({_key})",  1,  10000, _def_s, key=f"s_{_key}")
                _h = _cc3.number_input(f"Horizon ({_key})", 1,  10000, _def_h, key=f"h_{_key}")
                st.session_state["ds_hp_overrides"][_key] = {
                    "window": int(_w), "stride": int(_s), "horizon": int(_h)
                }

        st.markdown("---")
        n_synthetic = st.number_input("Number of synthetic series", 0, 10000, config.N_SYNTHETIC)

        st.markdown("**Forecasting models to benchmark:**")
        st.caption("Direct multi-step forecasting + per-instance preprocessing "
                   "(IQR clip → detrend → z-score). Ensemble blends top-3 by validation MAE.")
        enabled_models = []
        cA, cB, cC = st.columns(3)
        if cA.checkbox("Seasonal Naive",            value=True): enabled_models.append("SeasonalNaive")
        if cA.checkbox("Linear Regression (Ridge)", value=True): enabled_models.append("LinearRegression")
        if cA.checkbox("Random Forest (multi-out)", value=True): enabled_models.append("RandomForest")
        if cA.checkbox("Gradient Boosting (HistGBM)", value=True): enabled_models.append("GradientBoosting")
        if cB.checkbox("ARIMA (auto + seasonal)",   value=True): enabled_models.append("ARIMA")
        if cB.checkbox("Exponential Smoothing",     value=True): enabled_models.append("ExponentialSmoothing")
        if cB.checkbox("Theta",                     value=True): enabled_models.append("Theta")
        if cC.checkbox("Hybrid ARIMA + RF",         value=True): enabled_models.append("HybridARIMA_RF")
        if cC.checkbox("Ensemble (top-3 weighted)", value=True): enabled_models.append("Ensemble")
        st.caption("⚠ Optional — slow on short series:")
        if st.checkbox("CNN + BiLSTM (slow, optional)", value=False):
            enabled_models.append("CNNBiLSTM")

        if "CNNBiLSTM" in enabled_models:
            with st.expander("⚙️ CNN + BiLSTM Hyperparameters"):
                hc1, hc2, hc3, hc4 = st.columns(4)
                cnn_seq_len    = hc1.number_input("Sequence length", 8,   96,  config.CNN_SEQ_LEN)
                cnn_filters    = hc2.number_input("CNN filters",     8,  128,  config.CNN_FILTERS)
                lstm_units     = hc3.number_input("BiLSTM units",   16,  256,  config.LSTM_UNITS)
                cnn_epochs     = hc4.number_input("Max epochs",      5,  200,  config.CNN_EPOCHS)
                hc5, hc6 = st.columns(2)
                cnn_dropout    = hc5.slider("Dropout rate", 0.0, 0.5, config.CNN_DROPOUT, 0.05)
                cnn_batch_size = hc6.number_input("Batch size", 8, 128, config.CNN_BATCH_SIZE)
                config.CNN_SEQ_LEN    = int(cnn_seq_len)
                config.CNN_FILTERS    = int(cnn_filters)
                config.LSTM_UNITS     = int(lstm_units)
                config.CNN_EPOCHS     = int(cnn_epochs)
                config.CNN_DROPOUT    = float(cnn_dropout)
                config.CNN_BATCH_SIZE = int(cnn_batch_size)

    if not enabled_models:
        st.warning("Please select at least one forecasting model.")
        st.stop()

    st.markdown("---")

    # ── Action buttons ────────────────────────────────────────────────────────
    btn_col1, btn_col2 = st.columns([4, 1])
    run_clicked   = btn_col1.button("🚀 Run Training Pipeline", type="primary", use_container_width=True)
    clear_clicked = btn_col2.button("🗑 Clear Results", use_container_width=True,
                                    disabled=st.session_state["train_result"] is None)

    if clear_clicked:
        st.session_state["train_result"] = None
        if os.path.exists(_SNAPSHOT_PATH):
            os.remove(_SNAPSHOT_PATH)
        st.rerun()

    # ── Training run ──────────────────────────────────────────────────────────
    if run_clicked:
        log_area   = st.empty()
        prog_bar   = st.progress(0)
        status_box = st.empty()
        logs: list[str] = []

        def log(msg, level="info"):
            icon = {"info": "ℹ️", "success": "✅", "warning": "⚠️"}.get(level, "ℹ️")
            logs.append(f"{icon} {msg}")
            log_area.markdown("\n".join(logs[-20:]))

        def set_progress(step, total, label=""):
            prog_bar.progress(int(step / total * 100))
            status_box.caption(f"Stage {step}/{total}: {label}")

        try:
            from src.data_loader import load_selected_datasets
            from src.preprocessing import preprocess_all
            from src.windowing import generate_windows_for_dataset
            from src.synthetic_generator import generate_synthetic_dataset
            from src.benchmarking import run_benchmarks
            from src.meta_dataset_builder import build_meta_dataset
            from src.meta_learner import train_meta_learner
            from collections import Counter
            import datetime

            # Stage 1
            set_progress(1, 7, "Loading and preprocessing datasets")
            datasets = load_selected_datasets(_selected_keys)
            if not datasets:
                st.error("No datasets loaded — check file paths above.")
                st.stop()
            preprocessed = preprocess_all(datasets)
            for ds in preprocessed:
                log(f"Preprocessed '{ds['name']}': {len(ds['target_series']):,} steps, "
                    f"target='{ds['target']}'", "success")
                r = ds["report"]
                log(f"  Missing before cleaning: {r['missing_before']} ({r['missing_frac']:.1%})")

            # Stage 2
            set_progress(2, 7, "Generating time-series windows")
            all_windows: list = []
            _hp_ov = st.session_state.get("ds_hp_overrides", {})
            for ds in preprocessed:
                _key = ds["name"]
                _ov  = _hp_ov.get(_key, {})
                _reg_hp = config.DATASET_REGISTRY.get(_key, {})
                _w = _ov.get("window",  _reg_hp.get("window",  config.WINDOW_SIZE))
                _s = _ov.get("stride",  _reg_hp.get("stride",  config.STRIDE))
                _h = _ov.get("horizon", _reg_hp.get("horizon", config.HORIZON))
                w = generate_windows_for_dataset(
                    ds, window_size=int(_w), stride=int(_s), horizon=int(_h)
                )
                all_windows.extend(w)
                log(f"Generated {len(w)} windows from '{_key}' "
                    f"(window={_w}, stride={_s}, horizon={_h})", "success")

            # Stage 3
            set_progress(3, 7, "Generating synthetic time series")
            synth_instances = generate_synthetic_dataset(n_series=int(n_synthetic))
            all_instances   = all_windows + synth_instances
            log(f"Total: {len(all_windows)} real + {len(synth_instances)} synthetic "
                f"= {len(all_instances)}", "success")

            # Stage 4
            set_progress(4, 7, "Benchmarking forecasting algorithms…")
            bm_progress = st.progress(0)
            bm_text     = st.empty()

            def bm_callback(done, total):
                bm_progress.progress(done / total)
                bm_text.caption(f"Benchmarked {done}/{total} instances…")

            benchmarked = run_benchmarks(
                all_instances,
                enabled_models=enabled_models,
                progress_callback=bm_callback,
            )
            winners  = [b["best_model"] for b in benchmarked if b.get("best_model")]
            win_dist = dict(Counter(winners))
            log(f"Benchmarking complete — wins: {win_dist}", "success")
            bm_progress.empty(); bm_text.empty()

            # Stage 5
            set_progress(5, 7, "Building meta-dataset")
            meta_df = build_meta_dataset(benchmarked)
            log(f"Meta-dataset: {len(meta_df)} labeled instances", "success")
            if len(meta_df) < 10:
                st.error("Too few labeled instances. Reduce window size or add synthetic series.")
                st.stop()

            # Stage 6
            set_progress(6, 7, "Training meta-learning classifier")
            eval_result = train_meta_learner(meta_df)
            log(f"Meta-learner: {eval_result['best_classifier']}, "
                f"accuracy={eval_result['test_accuracy']:.2%}", "success")

            # ── Persist immediately — BEFORE any display code so that ─────────
            # navigating away at this point still saves the results.
            train_result = {
                "trained_at":            datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "enabled_models":        enabled_models,
                "n_total_instances":     len(all_instances),
                "n_real_windows":        len(all_windows),
                "n_synthetic":           len(synth_instances),
                "n_meta_instances":      len(meta_df),
                "best_classifier":       eval_result["best_classifier"],
                "test_accuracy":         eval_result["test_accuracy"],
                "test_precision":        eval_result["test_precision"],
                "test_recall":           eval_result["test_recall"],
                "test_f1":               eval_result["test_f1"],
                "n_train":               eval_result["n_train"],
                "n_test":                eval_result["n_test"],
                "win_distribution":      win_dist,
                "preprocessing_reports": [ds["report"] for ds in preprocessed],
            }
            st.session_state["train_result"] = train_result   # survives navigation
            _save_snapshot(train_result)                       # survives refresh

            # Stage 7
            set_progress(7, 7, "Complete!")
            log("All artifacts saved.", "success")
            log_area.empty(); prog_bar.empty(); status_box.empty()

        except Exception as exc:
            st.exception(exc)
            st.stop()

    # ── Results panel ─────────────────────────────────────────────────────────
    # Check session_state first; if empty, attempt a live disk recovery so that
    # even a mid-run interruption (user navigated away before the run finished)
    # shows whatever results were saved to disk by train_meta_learner.
    tr = st.session_state.get("train_result")
    if tr is None:
        tr = _load_from_eval_report()
        if tr is not None:
            st.session_state["train_result"] = tr   # cache for this session

    if tr is not None:
        if tr.get("_restored_from_disk"):
            st.info("🔄 Results restored from a previous training run.")
        _render_training_results(tr)
    else:
        st.info("Configure the pipeline above and click **Run Training Pipeline** to start.")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 4 — BENCHMARK RESULTS                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == PAGES[3]:
    st.title("📈 Benchmark Results")
    st.markdown("Detailed results from benchmarking forecasting algorithms on all instances.")
    st.markdown("---")

    if not os.path.exists(config.BENCHMARK_CSV):
        st.warning("No benchmark results found. Run the **Training Pipeline** first.")
    else:
        from src.evaluation import plot_model_win_distribution, plot_benchmark_summary

        bm_df   = pd.read_csv(config.BENCHMARK_CSV)
        meta_df = pd.read_csv(config.META_DATASET_CSV) if os.path.exists(config.META_DATASET_CSV) else bm_df

        # ── Top-line metrics ──────────────────────────────────────────────────
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Instances",    len(bm_df))
        real_count = int(bm_df["is_real"].sum()) if "is_real" in bm_df.columns else "N/A"
        col2.metric("Real Instances",     real_count)
        col3.metric("Unique Best Models", bm_df["best_model"].nunique() if "best_model" in bm_df.columns else "N/A")

        st.markdown("---")

        # ── Win distribution + box plots ──────────────────────────────────────
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(
                plot_model_win_distribution(meta_df if "best_model" in meta_df.columns else bm_df),
                use_container_width=True,
            )
        with col_b:
            st.plotly_chart(plot_benchmark_summary(meta_df), use_container_width=True)

        # ── Mean RMSE bar chart ───────────────────────────────────────────────
        rmse_cols = [c for c in meta_df.columns if c.endswith("_rmse")]
        if rmse_cols:
            st.markdown("#### Mean RMSE per Algorithm")
            mean_rmse = {c.replace("_rmse", ""): meta_df[c].dropna().mean() for c in rmse_cols}
            fig_rmse = go.Figure(go.Bar(
                x=list(mean_rmse.keys()),
                y=list(mean_rmse.values()),
                marker_color="#636EFA",
                text=[f"{v:.2f}" for v in mean_rmse.values()],
                textposition="outside",
            ))
            fig_rmse.update_layout(
                title="Mean RMSE Across All Instances",
                xaxis_title="Algorithm", yaxis_title="Mean RMSE",
                height=350,
            )
            st.plotly_chart(fig_rmse, use_container_width=True)

        # ── Per-model forecast visualisation ─────────────────────────────────
        st.markdown("---")
        st.subheader("🔭 Per-Model Forecast Visualisation")
        st.markdown(
            "Browse the exact train/test splits and predictions already computed "
            "during training — no re-fitting required."
        )

        _COLORS = {
            "SeasonalNaive":        "#B6E880",
            "LinearRegression":     "#636EFA",
            "RandomForest":         "#00CC96",
            "GradientBoosting":     "#FFD600",
            "ARIMA":                "#EF553B",
            "ExponentialSmoothing": "#FFA15A",
            "Theta":                "#19D3F3",
            "HybridARIMA_RF":       "#FF6692",
            "Ensemble":             "#FF4F00",
            "CNNBiLSTM":            "#AB63FA",
        }

        if not os.path.exists(config.PREDICTIONS_PATH):
            st.info(
                "Predictions archive not found. Re-run the **Training Pipeline** — "
                "predictions are now saved automatically during benchmarking."
            )
        else:
            # Reload archive whenever the file is newer than what's cached
            _archive_mtime = os.path.getmtime(config.PREDICTIONS_PATH)
            if (
                "pred_archive" not in st.session_state
                or st.session_state.get("pred_archive_mtime") != _archive_mtime
            ):
                from src.utils import load_joblib
                with st.spinner("Loading predictions archive…"):
                    st.session_state["pred_archive"]       = load_joblib(config.PREDICTIONS_PATH)
                    st.session_state["pred_archive_mtime"] = _archive_mtime

            _archive: dict = st.session_state["pred_archive"]
            _total = len(_archive)

            # ── Filters ───────────────────────────────────────────────────────
            # Source = actual dataset name (energy, airquality, …); never "synthetic"
            # Type   = Real / Synthetic (orthogonal to source)
            _real_sources  = sorted({v["source"] for v in _archive.values() if v.get("is_real")})
            _fc1, _fc2, _fc3 = st.columns([2, 2, 2])
            with _fc1:
                _src_filter = st.selectbox(
                    "Filter by dataset source",
                    ["All"] + _real_sources,
                    help="Shows only real dataset names. Use Type filter to include/exclude synthetic.",
                )
            with _fc2:
                _type_filter = st.selectbox("Filter by type", ["All", "Real", "Synthetic"])
            with _fc3:
                _best_metric = st.selectbox(
                    "★ Best model by",
                    ["RMSE", "MAPE"],
                    help="Which metric determines which model is highlighted as best for each instance.",
                )

            # Build filtered index list
            _filtered_ids = [
                i for i, v in _archive.items()
                if (
                    _src_filter == "All"
                    or (v.get("is_real") and v["source"] == _src_filter)
                )
                and (
                    _type_filter == "All"
                    or (_type_filter == "Real"      and     v.get("is_real"))
                    or (_type_filter == "Synthetic" and not v.get("is_real"))
                )
            ]

            _n_real  = sum(1 for v in _archive.values() if v.get("is_real"))
            _n_synth = _total - _n_real
            st.caption(f"Archive: **{_total}** instances — {_n_real} real, {_n_synth} synthetic")

            if not _filtered_ids:
                if _type_filter == "Real" and _n_real == 0:
                    st.warning(
                        "No real instances found in the archive. "
                        "Make sure the dataset CSV files exist at the configured paths "
                        "and re-run the Training Pipeline."
                    )
                else:
                    st.warning("No instances match the selected filters.")
            else:
                _slider_max = len(_filtered_ids) - 1
                _pos = st.slider(
                    f"Instance ({len(_filtered_ids)} match)",
                    0, _slider_max, 0,
                    help="Each position is one benchmarked window from the training run.",
                )
                _inst_id  = _filtered_ids[_pos]
                _inst     = _archive[_inst_id]
                _train_w  = _inst["train"]
                _test_w   = _inst["test"]
                _preds_d  = _inst["predictions"]   # {model_name: np.ndarray}
                _scores_d = _inst["scores"]         # {model_name: {mae, rmse, mape}}
                # Recompute best model using the user-selected metric
                _metric_key = _best_metric.lower()
                _best = min(
                    (m for m in _scores_d if _metric_key in _scores_d[m]
                     and _scores_d[m][_metric_key] is not None
                     and not (isinstance(_scores_d[m][_metric_key], float) and np.isnan(_scores_d[m][_metric_key]))),
                    key=lambda m: _scores_d[m][_metric_key],
                    default=_inst.get("best_model"),
                )
                _n_tr     = len(_train_w)
                _n_te     = len(_test_w)
                _x_train  = list(range(_n_tr))
                _x_test   = list(range(_n_tr, _n_tr + _n_te))

                # Instance header
                _ic1, _ic2, _ic3, _ic4 = st.columns(4)
                _ic1.metric("Instance ID",  _inst_id)
                _ic2.metric("Source",       _inst["source"].title())
                _ic3.metric("Type",         "Real" if _inst["is_real"] else "Synthetic")
                _ic4.metric("Best Model",   _best or "—")

                # ── Tabs — best model first so it opens by default ───────────
                _model_names = list(_preds_d.keys())
                if _best and _best in _model_names:
                    _model_names = [_best] + [m for m in _model_names if m != _best]

                def _tab_label(name):
                    return f"⭐ {name}" if name == _best else name

                _tabs = st.tabs([_tab_label(m) for m in _model_names])

                for _tab, _name in zip(_tabs, _model_names):
                    with _tab:
                        _preds   = _preds_d[_name]
                        _sc      = _scores_d.get(_name, {})
                        _color   = _COLORS.get(_name, "#636EFA")
                        _has_nan = np.isnan(_preds).all() if len(_preds) else True

                        # Metric badges
                        _mc1, _mc2, _mc3 = st.columns(3)
                        if _has_nan:
                            _mc1.metric("MAE",  "N/A")
                            _mc2.metric("RMSE", "N/A")
                            _mc3.metric("MAPE", "N/A")
                        else:
                            _mc1.metric("MAE",  f"{_sc.get('mae',  float('nan')):.4f}")
                            _mc2.metric("RMSE", f"{_sc.get('rmse', float('nan')):.4f}",
                                        delta="best" if _name == _best else None,
                                        delta_color="normal")
                            _mc3.metric("MAPE", f"{_sc.get('mape', float('nan')):.2f}%")

                        # Forecast plot
                        _fig = go.Figure()
                        _fig.add_trace(go.Scatter(
                            x=_x_train, y=_train_w,
                            name="Train history", mode="lines",
                            line=dict(color="#AAAAAA", width=1.2),
                        ))
                        _fig.add_trace(go.Scatter(
                            x=_x_test, y=_test_w,
                            name="Actual (test)", mode="lines",
                            line=dict(color="#00CC96", width=2.5),
                        ))
                        if not _has_nan:
                            _fig.add_trace(go.Scatter(
                                x=_x_test, y=_preds,
                                name=f"{_name} forecast", mode="lines",
                                line=dict(color=_color, width=2.5, dash="dash"),
                            ))
                        _fig.add_vrect(
                            x0=_n_tr, x1=_n_tr + _n_te,
                            fillcolor="rgba(255,255,200,0.12)",
                            layer="below", line_width=0,
                            annotation_text="Forecast zone",
                            annotation_position="top left",
                        )
                        _fig.update_layout(
                            title=dict(
                                text=(
                                    f"<b>{_name}</b>"
                                    f"{'  ⭐ Best model on this instance' if _name == _best else ''}"
                                    f" — instance #{_inst_id} · {_inst['source']} · "
                                    f"train {_n_tr} steps → forecast {_n_te} steps"
                                ),
                                font=dict(size=14),
                            ),
                            xaxis_title="Time Step",
                            yaxis_title="Value",
                            legend=dict(orientation="h", y=-0.22),
                            height=400,
                            margin=dict(t=60, b=65),
                            hovermode="x unified",
                        )
                        st.plotly_chart(_fig, use_container_width=True)

                        # Prediction vs actual detail table
                        if not _has_nan:
                            with st.expander("📋 Predicted vs Actual (all test steps)"):
                                _tbl = pd.DataFrame({
                                    "Step":      list(range(1, _n_te + 1)),
                                    "Actual":    _test_w.round(4),
                                    "Predicted": _preds.round(4),
                                    "Abs Error": np.abs(_test_w - _preds).round(4),
                                })
                                st.dataframe(_tbl, use_container_width=True, hide_index=True)

        # ── Benchmark table ───────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Full Benchmark Table (sample)")
        st.dataframe(bm_df.head(100), use_container_width=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 5 — META-LEARNING RESULTS                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == PAGES[4]:
    st.title("🧠 Meta-Learning Results")
    st.markdown("Performance of the supervised meta-classifier that predicts the best algorithm.")
    st.markdown("---")

    if not os.path.exists(config.EVAL_REPORT_PATH):
        st.warning("No evaluation report found. Run the **Training Pipeline** first.")
    else:
        from src.evaluation import (
            plot_confusion_matrix, plot_feature_importance, plot_baseline_comparison
        )

        report = load_json(config.EVAL_REPORT_PATH)

        # ── Key metrics ───────────────────────────────────────────────────────
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Best Classifier",  report["best_classifier"])
        c2.metric("Test Accuracy",    f"{report['test_accuracy']:.1%}")
        c3.metric("Test Precision",   f"{report['test_precision']:.1%}")
        c4.metric("Test Recall",      f"{report['test_recall']:.1%}")
        c5.metric("Test F1",          f"{report['test_f1']:.1%}")

        st.markdown("---")

        # ── CV scores ─────────────────────────────────────────────────────────
        cv_metric_label = report.get("cv_metric", "f1_macro").replace("_", " ").title()
        st.subheader(f"Cross-Validation {cv_metric_label} by Classifier")
        cv_col = f"CV {cv_metric_label}"
        cv_df = pd.DataFrame.from_dict(
            report["cv_scores"], orient="index", columns=[cv_col]
        ).reset_index().rename(columns={"index": "Classifier"})
        cv_df[cv_col] = cv_df[cv_col].round(4)

        fig_cv = px.bar(
            cv_df, x="Classifier", y=cv_col, color="Classifier",
            color_discrete_sequence=px.colors.qualitative.Plotly,
            text=cv_df[cv_col].apply(lambda v: f"{v:.1%}"),
        )
        fig_cv.update_traces(textposition="outside")
        fig_cv.update_layout(yaxis=dict(range=[0, 1.05], tickformat=".0%"), height=350, showlegend=False)
        st.plotly_chart(fig_cv, use_container_width=True)

        # ── Plots side-by-side ────────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Confusion Matrix")
            fig_cm = plot_confusion_matrix(report["confusion_matrix"], report["class_names"])
            st.plotly_chart(fig_cm, use_container_width=True)

        with col2:
            st.subheader("Baseline Comparison")
            fig_bl = plot_baseline_comparison(report["baselines"])
            st.plotly_chart(fig_bl, use_container_width=True)

        # ── Feature importance ────────────────────────────────────────────────
        if report.get("feature_importances"):
            st.subheader("Feature Importance")
            fig_fi = plot_feature_importance(report["feature_importances"], top_n=15)
            st.plotly_chart(fig_fi, use_container_width=True)

            # Table
            fi_df = pd.DataFrame.from_dict(
                report["feature_importances"], orient="index", columns=["Importance"]
            ).sort_values("Importance", ascending=False)
            with st.expander("Full feature importance table"):
                st.dataframe(fi_df.reset_index().rename(columns={"index":"Feature"}),
                             use_container_width=True)

        # ── Meta-dataset preview ──────────────────────────────────────────────
        if os.path.exists(config.META_DATASET_CSV):
            st.subheader("Meta-Dataset Preview")
            meta_df = pd.read_csv(config.META_DATASET_CSV)
            st.caption(f"{len(meta_df)} instances × {len(meta_df.columns)} columns")
            feature_cols = report.get("feature_columns", [])
            display_cols = feature_cols[:10] + ["best_model", "source"] if feature_cols else list(meta_df.columns[:12])
            display_cols = [c for c in display_cols if c in meta_df.columns]
            st.dataframe(meta_df[display_cols].head(50), use_container_width=True)

        # ── Per-class breakdown ───────────────────────────────────────────────
        if report.get("per_class_metrics"):
            st.subheader("Per-Class Performance")
            pc_df = pd.DataFrame(report["per_class_metrics"]).T
            st.dataframe(pc_df.style.format("{:.2%}", subset=["precision","recall","f1-score"]),
                         use_container_width=True)

        # ── Global Classifier Metric Results ──────────────────────────────────
        st.markdown("---")
        st.subheader("🌐 Global Classifier Metric Results")
        st.caption("Recomputed live from saved artifacts — no retraining needed.")

        _gcm_ok = (
            os.path.exists(config.META_DATASET_CSV)
            and os.path.exists(config.META_MODEL_PATH)
            and os.path.exists(config.SCALER_PATH)
            and os.path.exists(config.ENCODER_PATH)
            and os.path.exists(config.FEATURE_LIST_PATH)
        )
        if not _gcm_ok:
            st.warning("Missing artifacts — run the Training Pipeline first.")
        else:
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                classification_report, roc_curve, auc,
            )
            from sklearn.preprocessing import label_binarize
            from sklearn.model_selection import train_test_split
            from src.utils import load_joblib, load_json as _lj

            _meta_df   = pd.read_csv(config.META_DATASET_CSV)
            _feat_cols = _lj(config.FEATURE_LIST_PATH)
            _model     = load_joblib(config.META_MODEL_PATH)
            _scaler    = load_joblib(config.SCALER_PATH)
            _encoder   = load_joblib(config.ENCODER_PATH)

            # Determine label column (family or model)
            _label_col = "best_family" if "best_family" in _meta_df.columns else "best_model"
            _meta_df   = _meta_df.dropna(subset=[_label_col] + _feat_cols)

            X_all = _meta_df[_feat_cols].values
            y_str = _meta_df[_label_col].values
            y_enc = _encoder.transform(y_str)

            X_scaled = _scaler.transform(X_all)
            _, X_test, _, y_test = train_test_split(
                X_scaled, y_enc,
                test_size=config.META_TEST_SIZE,
                random_state=config.RANDOM_STATE,
                stratify=y_enc,
            )

            y_pred      = _model.predict(X_test)
            classes     = _encoder.classes_
            n_classes   = len(classes)

            # ── Top-1 and Top-2 accuracy ──────────────────────────────────────
            top1_acc = accuracy_score(y_test, y_pred)

            top2_acc = None
            if hasattr(_model, "predict_proba"):
                proba     = _model.predict_proba(X_test)
                top2_pred = np.argsort(proba, axis=1)[:, -2:]   # top-2 indices
                top2_acc  = np.mean([y_test[i] in top2_pred[i] for i in range(len(y_test))])

            # ── Standard metrics (macro) ──────────────────────────────────────
            prec_mac  = precision_score(y_test, y_pred, average="macro",  zero_division=0)
            rec_mac   = recall_score(   y_test, y_pred, average="macro",  zero_division=0)
            f1_mac    = f1_score(       y_test, y_pred, average="macro",  zero_division=0)
            prec_w    = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec_w     = recall_score(   y_test, y_pred, average="weighted", zero_division=0)
            f1_w      = f1_score(       y_test, y_pred, average="weighted", zero_division=0)

            # ── Summary metric card ───────────────────────────────────────────
            if top2_acc is not None:
                _c1, _c2, _c3 = st.columns([1, 1, 4])
                _c1.metric("Top-2 Accuracy", f"{top2_acc:.1%}",
                           help="True label is within the 2 highest-confidence predictions")

            # ── Per-class table (precision / recall / f1 / support) ───────────
            st.markdown("**Per-Class Breakdown**")
            _cr = classification_report(y_test, y_pred, target_names=classes,
                                        output_dict=True, zero_division=0)
            _cr_df = (
                pd.DataFrame(_cr).T
                .loc[classes, ["precision", "recall", "f1-score", "support"]]
                .rename(columns={"f1-score": "F1", "support": "Support"})
            )
            _cr_df["Support"] = _cr_df["Support"].astype(int)
            st.dataframe(
                _cr_df.style.format({"precision": "{:.1%}", "recall": "{:.1%}", "F1": "{:.1%}"}),
                use_container_width=True,
            )

            # ── ROC curves (one-vs-rest, macro + per-class) ───────────────────
            if hasattr(_model, "predict_proba") and n_classes >= 2:
                st.markdown("**ROC Curves (One-vs-Rest)**")
                y_bin   = label_binarize(y_test, classes=list(range(n_classes)))
                proba   = _model.predict_proba(X_test)

                fig_roc = go.Figure()
                _palette = px.colors.qualitative.Plotly

                macro_tpr_grid = np.linspace(0, 1, 200)
                macro_tpr_sum  = np.zeros(200)

                for i, cls_name in enumerate(classes):
                    if n_classes == 2 and i == 0:
                        continue   # binary: only plot positive class
                    _y_bin_i = y_bin[:, i] if y_bin.shape[1] > 1 else y_bin.ravel()
                    _p_i     = proba[:, i]
                    if len(np.unique(_y_bin_i)) < 2:
                        continue
                    fpr, tpr, _ = roc_curve(_y_bin_i, _p_i)
                    roc_auc_i   = auc(fpr, tpr)
                    macro_tpr_sum += np.interp(macro_tpr_grid, fpr, tpr)
                    fig_roc.add_trace(go.Scatter(
                        x=fpr, y=tpr, mode="lines",
                        name=f"{cls_name} (AUC={roc_auc_i:.2f})",
                        line=dict(color=_palette[i % len(_palette)]),
                    ))

                # Macro-average ROC
                macro_tpr = macro_tpr_sum / n_classes
                macro_auc = auc(macro_tpr_grid, macro_tpr)
                fig_roc.add_trace(go.Scatter(
                    x=macro_tpr_grid, y=macro_tpr, mode="lines",
                    name=f"Macro avg (AUC={macro_auc:.2f})",
                    line=dict(color="black", dash="dash", width=2),
                ))
                # Diagonal
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines",
                    line=dict(color="grey", dash="dot"),
                    showlegend=False,
                ))
                fig_roc.update_layout(
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    height=420,
                    legend=dict(orientation="v", x=1.01, y=1),
                )
                st.plotly_chart(fig_roc, use_container_width=True)

        # ── Cumulative Assumption Metric Results ───────────────────────────────
        st.markdown("---")
        st.subheader("📊 Cumulative Assumption Metric Results")
        st.caption(
            "If the classifier predicted family A but truth is B, "
            "we check whether the RMSE gap between A and B is within a tolerance. "
            "If yes, the prediction is assumed correct."
        )

        _cam_ok = _gcm_ok and os.path.exists(config.BENCHMARK_CSV)
        if not _cam_ok:
            st.warning("benchmark_results.csv not found — run Training Pipeline first.")
        else:
            # Map each family → its representative model name (same as inference.py)
            _FAM_REP = {
                "Smoothing": "ExponentialSmoothing",
                "ARIMA":     "ARIMA",
                "TreeML":    "RandomForest",
                "Linear":    "LinearRegression",
                "Ensemble":  "Ensemble",
            }

            _bm_df   = pd.read_csv(config.BENCHMARK_CSV)
            _mdf_cam = pd.read_csv(config.META_DATASET_CSV)

            _label_col_cam = "best_family" if "best_family" in _mdf_cam.columns else "best_model"
            _feat_cols_cam = _lj(config.FEATURE_LIST_PATH)
            _mdf_cam = _mdf_cam.dropna(subset=[_label_col_cam] + _feat_cols_cam)

            X_all_cam = _mdf_cam[_feat_cols_cam].values
            y_str_cam = _mdf_cam[_label_col_cam].values
            y_enc_cam = _encoder.transform(y_str_cam)
            X_sc_cam  = _scaler.transform(X_all_cam)

            _, X_te_cam, _, y_te_cam, idx_train, idx_test = train_test_split(
                X_sc_cam, y_enc_cam, _mdf_cam.index,
                test_size=config.META_TEST_SIZE,
                random_state=config.RANDOM_STATE,
                stratify=y_enc_cam,
            )

            y_pred_cam   = _model.predict(X_te_cam)
            test_meta    = _mdf_cam.loc[idx_test].reset_index(drop=True)
            test_bm      = _bm_df.iloc[idx_test].reset_index(drop=True) if len(_bm_df) == len(_mdf_cam) else None

            # If benchmark rows align with meta_df rows we can do RMSE lookup
            if test_bm is not None:
                thresholds  = [0.01, 0.05, 0.10, 0.20]
                cam_results = []

                for thr in thresholds:
                    assumed_correct = 0
                    skipped         = 0
                    for i in range(len(y_te_cam)):
                        true_enc  = y_te_cam[i]
                        pred_enc  = y_pred_cam[i]
                        if true_enc == pred_enc:
                            assumed_correct += 1
                            continue
                        true_fam = _encoder.inverse_transform([true_enc])[0]
                        pred_fam = _encoder.inverse_transform([pred_enc])[0]
                        true_rep = _FAM_REP.get(true_fam, true_fam)
                        pred_rep = _FAM_REP.get(pred_fam, pred_fam)
                        true_col = f"{true_rep}_rmse"
                        pred_col = f"{pred_rep}_rmse"
                        if true_col not in test_bm.columns or pred_col not in test_bm.columns:
                            skipped += 1
                            continue
                        rmse_true = test_bm.iloc[i][true_col]
                        rmse_pred = test_bm.iloc[i][pred_col]
                        if pd.isna(rmse_true) or pd.isna(rmse_pred) or rmse_true == 0:
                            skipped += 1
                            continue
                        rel_gap = abs(rmse_pred - rmse_true) / rmse_true
                        if rel_gap <= thr:
                            assumed_correct += 1
                    n_valid = len(y_te_cam) - skipped
                    cam_results.append({
                        "Threshold": f"{thr:.0%}",
                        "Assumed Correct": assumed_correct,
                        "Total Valid": n_valid,
                        "Assumed Accuracy": assumed_correct / n_valid if n_valid else 0,
                    })

                _cam_df = pd.DataFrame(cam_results)

                # Metric cards for each threshold
                _tcols = st.columns(len(thresholds))
                for _ti, row in _cam_df.iterrows():
                    _tcols[_ti].metric(
                        f"≤ {row['Threshold']} gap",
                        f"{row['Assumed Accuracy']:.1%}",
                        help=f"{row['Assumed Correct']} / {row['Total Valid']} instances"
                    )

                # Bar chart
                fig_cam = px.bar(
                    _cam_df, x="Threshold", y="Assumed Accuracy",
                    text=_cam_df["Assumed Accuracy"].apply(lambda v: f"{v:.1%}"),
                    color="Threshold",
                    color_discrete_sequence=px.colors.qualitative.Safe,
                )
                fig_cam.update_traces(textposition="outside")
                fig_cam.update_layout(
                    yaxis=dict(range=[0, 1.05], tickformat=".0%"),
                    height=320, showlegend=False,
                    xaxis_title="RMSE Relative Gap Tolerance",
                    yaxis_title="Assumed Accuracy",
                )
                st.plotly_chart(fig_cam, use_container_width=True)

                with st.expander("Detail table"):
                    st.dataframe(_cam_df, use_container_width=True)
            else:
                st.info("Row count mismatch between meta_dataset and benchmark_results — cannot align per-instance RMSE.")

        st.markdown("---")

        # ── Analysis insights ─────────────────────────────────────────────────
        st.subheader("📌 Key Insights")
        baselines = report["baselines"]
        meta_acc  = baselines["meta_learner"]
        majority  = baselines["majority_always"]
        random_   = baselines["random_choice"]

        st.markdown(f"""
        - The **{report['best_classifier']}** meta-learner achieves **{meta_acc:.1%}** test accuracy.
        - A random baseline would achieve **{random_:.1%}** (uniform class distribution).
        - A majority-class baseline achieves **{majority:.1%}**.
        - The meta-learner improves over the majority baseline by **{(meta_acc - majority)*100:.1f} percentage points**.
        """)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE 6 — UPLOAD & RECOMMEND                                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == PAGES[5]:
    st.title("🔍 Upload Dataset & Forecast")
    st.markdown(
        "Upload a time-series CSV, pick where to forecast, and compare the "
        "meta-learner's recommended algorithm against ground truth — or project "
        "into the future."
    )
    st.markdown("---")

    if not ARTIFACTS_READY:
        st.error("⚠️ Trained model artifacts not found. Please run the **Training Pipeline** first.")
        st.stop()

    # ── Step 1 — File upload ──────────────────────────────────────────────────
    st.subheader("1️⃣  Upload your time series")
    uploaded_file = st.file_uploader(
        "CSV file (one numeric column with values, optional timestamp column)",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            preview_df = pd.read_csv(uploaded_file)
            preview_df.columns = [c.strip() for c in preview_df.columns]
            uploaded_file.seek(0)
        except Exception as e:
            st.error(f"Could not parse CSV: {e}")
            st.stop()

        with st.expander("📄 Raw CSV preview", expanded=False):
            st.dataframe(preview_df.head(20), use_container_width=True)

        # ── Step 2 — Column selection ────────────────────────────────────────
        st.markdown("---")
        st.subheader("2️⃣  Configure columns")
        col1, col2 = st.columns(2)
        with col1:
            timestamp_col = st.selectbox(
                "Timestamp column (optional)",
                ["<none>"] + list(preview_df.columns),
                help="If present, the x-axis will use real timestamps; otherwise we use step indices.",
            )
            timestamp_col = None if timestamp_col == "<none>" else timestamp_col
        with col2:
            numeric_cols = [c for c in preview_df.columns
                            if pd.api.types.is_numeric_dtype(preview_df[c])]
            if not numeric_cols:
                st.error("No numeric columns found in this CSV.")
                st.stop()
            target_col = st.selectbox("Target column (to forecast)", numeric_cols)

        # Parse once and cache by uploaded filename + selections
        from src.inference import (
            load_artifacts, parse_uploaded_csv, predict_best_algorithm,
            run_forecast_backtest, run_forecast_future,
        )
        try:
            uploaded_file.seek(0)
            series, raw_df = parse_uploaded_csv(uploaded_file, timestamp_col, target_col)
        except Exception as e:
            st.error(f"Could not parse series: {e}")
            st.stop()

        n_pts = len(series)
        if n_pts < 30:
            st.error(f"Series too short ({n_pts} points). Need at least 30.")
            st.stop()

        # Build x-axis: timestamps if present, else integer index
        _has_time = isinstance(series.index, pd.DatetimeIndex)
        _x_full   = series.index if _has_time else np.arange(n_pts)
        _y_full   = series.values

        # ── Step 3 — Time-series viewer with range filter ────────────────────
        st.markdown("---")
        st.subheader("3️⃣  Explore the series")
        st.caption(f"Parsed **{n_pts:,}** valid points · "
                   f"x-axis: {'timestamps' if _has_time else 'step index'}")

        if _has_time:
            _ts_min, _ts_max = series.index.min().to_pydatetime(), series.index.max().to_pydatetime()
            _view_range = st.slider(
                "Visible time range",
                min_value=_ts_min, max_value=_ts_max,
                value=(_ts_min, _ts_max),
                format="YYYY-MM-DD HH:mm",
            )
            _mask = (series.index >= _view_range[0]) & (series.index <= _view_range[1])
            _x_view, _y_view = _x_full[_mask], _y_full[_mask]
        else:
            _view_range = st.slider("Visible step range", 0, n_pts - 1, (0, n_pts - 1))
            _x_view, _y_view = _x_full[_view_range[0]:_view_range[1] + 1], _y_full[_view_range[0]:_view_range[1] + 1]

        _fig_ts = go.Figure()
        _fig_ts.add_trace(go.Scatter(
            x=_x_view, y=_y_view, mode="lines",
            line=dict(width=1.4, color="#636EFA"), name=target_col,
        ))
        _fig_ts.update_layout(
            title=f"{target_col} — {len(_y_view):,} points in view",
            xaxis_title="Time" if _has_time else "Step",
            yaxis_title=target_col, height=380, hovermode="x unified",
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(_fig_ts, use_container_width=True)

        # ── Step 4 — Forecast configuration ──────────────────────────────────
        st.markdown("---")
        st.subheader("4️⃣  Configure your forecast")

        _mode = st.radio(
            "Forecast mode",
            ["🔁 Backtest (compare against actuals)",
             "🔮 Future (project beyond the series, no ground truth)"],
            horizontal=False,
        )
        is_backtest = _mode.startswith("🔁")

        # Window mode: auto vs custom
        _win_mode = st.radio(
            "Training window",
            ["Auto (use all available history)", "Custom (last N points)"],
            horizontal=True,
        )
        if _win_mode.startswith("Custom"):
            _max_win = n_pts - 1 if not is_backtest else n_pts - 2
            train_window = st.number_input(
                "Training window size (points)",
                min_value=30, max_value=_max_win,
                value=min(500, _max_win),
                help="Only the last N points before the forecast cutoff are used to train the model.",
            )
        else:
            train_window = None

        if is_backtest:
            cfg1, cfg2 = st.columns(2)
            with cfg1:
                if _has_time:
                    _split_ts = st.slider(
                        "Forecast cutoff (train ≤ cutoff < forecast)",
                        min_value=series.index[10].to_pydatetime(),
                        max_value=series.index[-2].to_pydatetime(),
                        value=series.index[int(n_pts * 0.8)].to_pydatetime(),
                        format="YYYY-MM-DD HH:mm",
                    )
                    split_idx = int(series.index.searchsorted(pd.Timestamp(_split_ts)))
                else:
                    split_idx = st.slider(
                        "Forecast cutoff (step index)",
                        min_value=10, max_value=n_pts - 2,
                        value=int(n_pts * 0.8),
                    )
            with cfg2:
                _max_h = n_pts - split_idx
                horizon_pts = st.number_input(
                    "Forecast horizon (points)",
                    min_value=1, max_value=_max_h,
                    value=min(config.HORIZON, _max_h),
                )
            st.caption(
                f"Train on **{(train_window or split_idx):,}** points → forecast next "
                f"**{horizon_pts}** points → compare to actual."
            )
        else:
            horizon_pts = st.number_input(
                "Forecast horizon (points to project into the future)",
                min_value=1, max_value=10000, value=config.HORIZON,
            )
            st.caption(
                f"Train on **{(train_window or n_pts):,}** points → project **{horizon_pts}** "
                f"points beyond the last observation."
            )

        # ── Step 5 — Run ─────────────────────────────────────────────────────
        st.markdown("---")
        if st.button("🚀 Run Recommendation & Forecast", type="primary", use_container_width=True):
            # Slice the series the meta-learner sees: the same training window
            # (so meta-features describe what the model will actually fit on).
            if is_backtest:
                _meta_input = _y_full[max(0, split_idx - train_window) if train_window else 0 : split_idx]
            else:
                _meta_input = _y_full[-train_window:] if train_window else _y_full

            with st.spinner("Extracting meta-features and consulting the classifier…"):
                artifacts  = load_artifacts()
                result     = predict_best_algorithm(_meta_input, artifacts)
                pred_model = result["predicted_model"]
                probs      = result["probabilities"]

            st.subheader("🎯 Algorithm Recommendation")
            st.success(f"Recommended model for this series: **{pred_model}**")

            if probs:
                prob_df = pd.DataFrame(probs.items(), columns=["Model", "Probability"]) \
                    .sort_values("Probability", ascending=False)
                fig_prob = px.bar(
                    prob_df, x="Model", y="Probability",
                    color="Probability", color_continuous_scale="Blues",
                    text=prob_df["Probability"].apply(lambda v: f"{v:.1%}"),
                )
                fig_prob.update_traces(textposition="outside")
                fig_prob.update_layout(
                    title="Classifier confidence per model",
                    yaxis=dict(range=[0, 1.05], tickformat=".0%"),
                    height=320, showlegend=False, margin=dict(t=50, b=40),
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            with st.expander("📐 Extracted Meta-Features"):
                feat_df = pd.DataFrame.from_dict(
                    result["meta_features"], orient="index", columns=["Value"]
                )
                feat_df["Value"] = feat_df["Value"].apply(
                    lambda v: round(v, 5) if isinstance(v, float) else v
                )
                st.dataframe(feat_df, use_container_width=True)

            # ── Run the forecast ─────────────────────────────────────────────
            st.markdown("---")
            st.subheader(f"📉 Forecast — {pred_model}")

            with st.spinner(f"Running {pred_model}…"):
                if is_backtest:
                    fc = run_forecast_backtest(
                        _y_full, split_idx=split_idx, horizon=int(horizon_pts),
                        model_name=pred_model, train_window=train_window,
                    )
                else:
                    fc = run_forecast_future(
                        _y_full, horizon=int(horizon_pts),
                        model_name=pred_model, train_window=train_window,
                    )

            if "error" in fc:
                st.error(f"Forecast error: {fc['error']}")
            else:
                _fig_fc = go.Figure()

                if is_backtest:
                    _train  = fc["train"]
                    _test   = fc["test"]
                    _preds  = fc["preds"]
                    _split  = fc["split_idx"]
                    _tr_start = _split - len(_train)

                    if _has_time:
                        _x_tr  = series.index[_tr_start:_split]
                        _x_te  = series.index[_split:_split + len(_test)]
                    else:
                        _x_tr  = np.arange(_tr_start, _split)
                        _x_te  = np.arange(_split, _split + len(_test))

                    _fig_fc.add_trace(go.Scatter(
                        x=_x_tr, y=_train, mode="lines", name="Training history",
                        line=dict(color="#AAAAAA", width=1.2),
                    ))
                    _fig_fc.add_trace(go.Scatter(
                        x=_x_te, y=_test, mode="lines", name="Actual",
                        line=dict(color="#00CC96", width=2.5),
                    ))
                    _fig_fc.add_trace(go.Scatter(
                        x=_x_te, y=_preds, mode="lines",
                        name=f"{pred_model} forecast",
                        line=dict(color="#EF553B", width=2.5, dash="dash"),
                    ))
                    _vline_x = _x_te[0] if len(_x_te) else _x_tr[-1]
                    if hasattr(_vline_x, "isoformat"):
                        _vline_x = _vline_x.isoformat()
                    _fig_fc.add_shape(
                        type="line", xref="x", yref="paper",
                        x0=_vline_x, x1=_vline_x, y0=0, y1=1,
                        line=dict(dash="dot", color="#888", width=1.5),
                    )
                    _fig_fc.add_annotation(
                        x=_vline_x, yref="paper", y=1.02,
                        text="Forecast start", showarrow=False,
                        font=dict(size=11, color="#888"),
                    )

                    m = fc["metrics"]
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("MAE",  f"{m['mae']:.4f}")
                    mc2.metric("RMSE", f"{m['rmse']:.4f}")
                    mc3.metric("MAPE", f"{m['mape']:.2f}%")
                else:
                    _train = fc["train"]
                    _preds = fc["preds"]

                    if _has_time:
                        _freq = pd.infer_freq(series.index) or (series.index[1] - series.index[0])
                        _last = series.index[-1]
                        try:
                            _future_idx = pd.date_range(
                                start=_last, periods=len(_preds) + 1, freq=_freq,
                            )[1:]
                        except Exception:
                            _step = series.index[-1] - series.index[-2]
                            _future_idx = [_last + _step * (i + 1) for i in range(len(_preds))]
                        _x_tr = series.index[-len(_train):]
                        _x_fc = _future_idx
                    else:
                        _x_tr = np.arange(n_pts - len(_train), n_pts)
                        _x_fc = np.arange(n_pts, n_pts + len(_preds))

                    _fig_fc.add_trace(go.Scatter(
                        x=_x_tr, y=_train, mode="lines", name="Training history",
                        line=dict(color="#AAAAAA", width=1.2),
                    ))
                    _fig_fc.add_trace(go.Scatter(
                        x=_x_fc, y=_preds, mode="lines",
                        name=f"{pred_model} future forecast",
                        line=dict(color="#EF553B", width=2.5, dash="dash"),
                    ))
                    _fig_fc.add_vline(
                        x=_x_fc[0] if len(_x_fc) else _x_tr[-1],
                        line_dash="dot", line_color="#888",
                        annotation_text="Now", annotation_position="top",
                    )
                    st.info("Future-mode forecast: no ground truth available → no error metrics.")

                _fig_fc.update_layout(
                    title=f"{pred_model} — {'backtest' if is_backtest else 'future projection'}",
                    xaxis_title="Time" if _has_time else "Step",
                    yaxis_title=target_col, height=440,
                    hovermode="x unified", legend=dict(orientation="h", y=-0.18),
                    margin=dict(t=50, b=60),
                )
                st.plotly_chart(_fig_fc, use_container_width=True)

                # Detail table
                with st.expander("📋 Forecast values"):
                    if is_backtest:
                        _tbl = pd.DataFrame({
                            "Step":      list(range(1, len(fc["test"]) + 1)),
                            "Actual":    np.round(fc["test"], 4),
                            "Predicted": np.round(fc["preds"], 4),
                            "Abs Error": np.round(np.abs(fc["test"] - fc["preds"]), 4),
                        })
                    else:
                        _tbl = pd.DataFrame({
                            "Step":      list(range(1, len(fc["preds"]) + 1)),
                            "Predicted": np.round(fc["preds"], 4),
                        })
                    st.dataframe(_tbl, use_container_width=True, hide_index=True)

    else:
        st.info(
            "Upload a CSV file above. The file can be any univariate or multivariate time-series — "
            "just select the target column you want to forecast."
        )

        # Demo: use one of the existing datasets as example
        st.markdown("---")
        st.markdown("#### 💡 Quick Demo — use an existing dataset")
        if st.button("Demo with Appliances Energy dataset"):
            if os.path.exists(config.ENERGY_PATH):
                from src.data_loader import load_energy_dataset
                from src.preprocessing import preprocess_dataset
                from src.inference import load_artifacts, predict_best_algorithm, run_recommended_forecast
                from src.evaluation import plot_time_series, plot_forecast_result

                ds   = load_energy_dataset(config.ENERGY_PATH)
                ds   = preprocess_dataset(ds)
                series = ds["target_series"].values[:500]

                artifacts  = load_artifacts()
                result     = predict_best_algorithm(series, artifacts)
                pred_model = result["predicted_model"]

                st.success(
                    f"Demo result: Recommended algorithm for the Appliances series is **{pred_model}**."
                )

                if result["probabilities"]:
                    prob_df = pd.DataFrame(result["probabilities"].items(), columns=["Model","Prob"])
                    fig = px.bar(prob_df, x="Model", y="Prob",
                                 title="Recommendation Probabilities",
                                 text=prob_df["Prob"].apply(lambda v: f"{v:.1%}"))
                    fig.update_layout(yaxis=dict(tickformat=".0%"), height=300)
                    st.plotly_chart(fig, use_container_width=True)

                fc_result = run_recommended_forecast(series, pred_model)
                if "error" not in fc_result:
                    fig_fc = plot_forecast_result(
                        fc_result["train"], fc_result["test"],
                        fc_result["preds"], pred_model
                    )
                    st.plotly_chart(fig_fc, use_container_width=True)
