"""
evaluation.py — Generate evaluation visualizations saved to disk.
Returns Plotly figures that can also be displayed in Streamlit.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from src import config


def plot_confusion_matrix(cm: list, class_names: list) -> go.Figure:
    """Return a Plotly heatmap of the confusion matrix."""
    z_text = [[str(v) for v in row] for row in cm]
    fig = go.Figure(go.Heatmap(
        z=cm, x=class_names, y=class_names,
        text=z_text, texttemplate="%{text}",
        colorscale="Blues", showscale=True,
    ))
    fig.update_layout(
        title="Confusion Matrix — Meta-Learner",
        xaxis_title="Predicted", yaxis_title="Actual",
        height=450, font=dict(size=13),
    )
    return fig


def plot_feature_importance(importances: dict, top_n: int = 15) -> go.Figure:
    """Return a horizontal bar chart of feature importances."""
    sorted_fi = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, values = zip(*sorted_fi) if sorted_fi else ([], [])

    fig = go.Figure(go.Bar(
        x=list(values), y=list(features),
        orientation="h",
        marker_color="#636EFA",
    ))
    fig.update_layout(
        title=f"Top {top_n} Meta-Features by Importance",
        xaxis_title="Importance", yaxis_title="Feature",
        height=max(400, top_n * 28), yaxis=dict(autorange="reversed"),
        font=dict(size=12),
    )
    return fig


def plot_model_win_distribution(meta_df: pd.DataFrame) -> go.Figure:
    """Pie chart showing which forecasting algorithm won most instances."""
    counts = meta_df["best_model"].value_counts().reset_index()
    counts.columns = ["model", "count"]
    fig = px.pie(
        counts, names="model", values="count",
        title="Forecasting Algorithm Win Distribution",
        color_discrete_sequence=px.colors.qualitative.Plotly,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=420, font=dict(size=13))
    return fig


def plot_benchmark_summary(meta_df: pd.DataFrame) -> go.Figure:
    """Box plot of RMSE scores per forecasting algorithm."""
    rmse_cols = [c for c in meta_df.columns if c.endswith("_rmse")]
    if not rmse_cols:
        return go.Figure()

    records = []
    for col in rmse_cols:
        model = col.replace("_rmse", "")
        for val in meta_df[col].dropna():
            records.append({"Model": model, "RMSE": val})

    df_long = pd.DataFrame(records)
    fig = px.box(
        df_long, x="Model", y="RMSE", color="Model",
        title="RMSE Distribution per Forecasting Algorithm",
        color_discrete_sequence=px.colors.qualitative.Plotly,
    )
    fig.update_layout(height=420, showlegend=False, font=dict(size=13))
    return fig


def plot_baseline_comparison(baselines: dict) -> go.Figure:
    """Bar chart comparing meta-learner vs baselines."""
    names  = list(baselines.keys())
    values = list(baselines.values())
    colors = ["#EF553B" if n != "meta_learner" else "#00CC96" for n in names]

    fig = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        text=[f"{v:.1%}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Meta-Learner vs Baseline Classifiers (Accuracy)",
        yaxis=dict(range=[0, 1.05], tickformat=".0%"),
        xaxis_title="Classifier", yaxis_title="Accuracy",
        height=380, font=dict(size=13),
    )
    return fig


def plot_time_series(values: np.ndarray, title: str = "Time Series") -> go.Figure:
    """Simple line chart of a time-series array."""
    fig = go.Figure(go.Scatter(y=values, mode="lines", line=dict(width=1.5)))
    fig.update_layout(
        title=title, xaxis_title="Time Step", yaxis_title="Value",
        height=320, font=dict(size=12), margin=dict(t=50, b=30),
    )
    return fig


def plot_forecast_result(
    train: np.ndarray,
    test: np.ndarray,
    preds: np.ndarray,
    model_name: str,
) -> go.Figure:
    """Actual vs. predicted plot for a single forecasting run."""
    n_train = len(train)
    n_test  = len(test)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(n_train)), y=train,
        name="Train", line=dict(color="#636EFA", width=1.5)
    ))
    test_x = list(range(n_train, n_train + n_test))
    fig.add_trace(go.Scatter(
        x=test_x, y=test,
        name="Actual", line=dict(color="#00CC96", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=test_x, y=preds,
        name=f"Predicted ({model_name})",
        line=dict(color="#EF553B", dash="dash", width=2)
    ))
    fig.update_layout(
        title=f"Forecast — {model_name}",
        xaxis_title="Time Step", yaxis_title="Value",
        height=380, font=dict(size=12),
    )
    return fig
