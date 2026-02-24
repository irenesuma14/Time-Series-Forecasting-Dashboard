import os
from io import StringIO
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import trainer

st.set_page_config(page_title="Time-Series Forecasting", layout="wide")
st.title("Time-Series Forecasting Dashboard")

MODEL_PATH = "artifacts/prophet_model.pkl"


@st.cache_data(show_spinner=False)
def load_csv(upload) -> pd.DataFrame:
    return pd.read_csv(upload)


def plot_forecast(train: pd.DataFrame, test: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train["ds"], y=train["y"], name="Train", mode="lines"))
    if not test.empty:
        fig.add_trace(
            go.Scatter(x=test["ds"], y=test["y"], name="Test", mode="lines", line=dict(color="#1f77b4"))
        )

    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat"],
            name="Forecast",
            mode="lines",
            line=dict(color="#ff7f0e", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_lower"],
            fill="tonexty",
            mode="lines",
            line=dict(width=0),
            name="Confidence",
            fillcolor="rgba(255,127,14,0.15)",
        )
    )

    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified")
    return fig


def render_metrics(mae_val: float, mape_val: float):
    cols = st.columns(2)
    cols[0].metric("MAE", f"{mae_val:,.3f}" if pd.notna(mae_val) else "n/a")
    cols[1].metric("MAPE", f"{mape_val:,.2f}%" if pd.notna(mape_val) else "n/a")


def main():
    st.sidebar.header("1) Data")
    upload = st.sidebar.file_uploader("CSV file", type=["csv"])

    if upload is None:
        st.info("Upload a CSV to get started.")
        return

    df = load_csv(upload)

    st.sidebar.header("2) Columns")
    date_col = st.sidebar.selectbox("Date column", df.columns)
    target_col = st.sidebar.selectbox("Target column", [c for c in df.columns if c != date_col])

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, target_col]).sort_values(date_col)

    if df.empty:
        st.error("No valid rows after parsing dates and target values.")
        return

    st.sidebar.header("3) Date range")
    min_date, max_date = df[date_col].min().date(), df[date_col].max().date()
    start_date, end_date = st.sidebar.date_input("Range", (min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(start_date, tuple):
        start_date, end_date = start_date

    mask = (df[date_col] >= pd.to_datetime(start_date)) & (df[date_col] <= pd.to_datetime(end_date))
    df_range = df.loc[mask].copy()

    st.sidebar.header("4) Train/Test")
    train_ratio = st.sidebar.slider("Train ratio", 0.5, 0.95, 0.8, 0.05)
    seasonality_mode = st.sidebar.selectbox("Seasonality mode", ["additive", "multiplicative"], index=0)

    st.subheader("Data preview")
    st.dataframe(df_range.head(200))

    if len(df_range) < 10:
        st.warning("Need at least 10 rows after filtering to train Prophet.")
        return

    if st.button("Train model", type="primary"):
        try:
            result = trainer.train_prophet(
                df=df_range,
                date_col=date_col,
                target_col=target_col,
                train_ratio=train_ratio,
                seasonality_mode=seasonality_mode,
            )
            st.session_state["train_result"] = result
            st.success("Model trained.")
        except Exception as exc:  # pragma: no cover - user feedback path
            st.error(f"Training failed: {exc}")

    result: Optional[trainer.TrainResult] = st.session_state.get("train_result")
    if result:
        render_metrics(result.mae, result.mape)
        st.plotly_chart(plot_forecast(result.train, result.test, result.forecast), use_container_width=True)
        st.download_button(
            "Download forecast CSV",
            data=result.forecast.to_csv(index=False),
            file_name="forecast.csv",
            mime="text/csv",
        )

    st.subheader("Model persistence")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Save model"):
            if not result:
                st.error("Train a model before saving.")
            else:
                path = trainer.save_model(result.model, MODEL_PATH)
                st.success(f"Saved to {path}")
    with c2:
        if st.button("Load saved model"):
            try:
                loaded = trainer.load_model(MODEL_PATH)
                st.session_state["loaded_model"] = loaded
                st.success("Model loaded.")
            except FileNotFoundError:
                st.error("No saved model found.")
    with c3:
        periods = st.number_input("Forecast periods", min_value=1, max_value=365, value=30)
        if st.button("Forecast with saved model"):
            model = st.session_state.get("loaded_model")
            if model is None:
                st.error("Load a saved model first.")
            else:
                fc = trainer.forecast_with_model(model, int(periods))
                base_train = result.train if result else pd.DataFrame(columns=["ds", "y"])
                base_test = result.test if result else pd.DataFrame(columns=["ds", "y"])
                st.plotly_chart(plot_forecast(base_train, base_test, fc), use_container_width=True)


if __name__ == "__main__":
    main()
