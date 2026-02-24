import os
from dataclasses import dataclass
from typing import Tuple, Optional

import joblib
import pandas as pd
from prophet import Prophet

from src.metrics import mae, mape


@dataclass
class TrainResult:
    model: Prophet
    forecast: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    mae: float
    mape: float


def _prepare(df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
    data = df[[date_col, target_col]].copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data = data.rename(columns={date_col: "ds", target_col: "y"})
    data = data.dropna(subset=["ds", "y"])
    data = data.sort_values("ds")
    return data


def _time_split(df: pd.DataFrame, train_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ratio = min(max(train_ratio, 0.5), 0.95)
    split_idx = max(1, int(len(df) * ratio))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def train_prophet(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    train_ratio: float = 0.8,
    seasonality_mode: str = "additive",
) -> TrainResult:
    data = _prepare(df, date_col, target_col)
    if data.empty:
        raise ValueError("No valid rows after cleaning; check date/target columns.")

    train, test = _time_split(data, train_ratio)

    model = Prophet(seasonality_mode=seasonality_mode, interval_width=0.9)
    model.fit(train)

    periods = len(test) if len(test) > 0 else 0
    future = model.make_future_dataframe(periods=periods, freq=None)
    forecast = model.predict(future)

    if periods > 0:
        fc_tail = forecast.tail(periods)
        y_true = test["y"].reset_index(drop=True)
        y_pred = fc_tail["yhat"].reset_index(drop=True)
        result_mae = mae(y_true, y_pred)
        result_mape = mape(y_true, y_pred)
    else:
        result_mae = float("nan")
        result_mape = float("nan")

    return TrainResult(
        model=model,
        forecast=forecast,
        train=train,
        test=test,
        mae=result_mae,
        mape=result_mape,
    )


def save_model(model: Prophet, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: str) -> Prophet:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at {path}")
    return joblib.load(path)


def forecast_with_model(model: Prophet, periods: int) -> pd.DataFrame:
    """Generate a forecast for additional periods using an already-fitted model."""
    future = model.make_future_dataframe(periods=periods, freq=None)
    forecast = model.predict(future)
    return forecast
