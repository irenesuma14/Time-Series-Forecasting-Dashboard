import numpy as np
import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Return mean absolute error."""
    diff = (y_true - y_pred).abs()
    return float(diff.mean()) if not diff.empty else float("nan")


def mape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Return mean absolute percentage error (ignores zero/near-zero actuals)."""
    y_true, y_pred = y_true.astype(float), y_pred.astype(float)
    mask = y_true.abs() > 1e-9
    if not mask.any():
        return float("nan")
    pct_err = ((y_true[mask] - y_pred[mask]).abs() / y_true[mask].abs()) * 100
    return float(pct_err.mean())
