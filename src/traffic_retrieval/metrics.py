"""Metrics used in traffic-forecasting evaluations."""

from __future__ import annotations

import numpy as np


def traffic_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction - target
    mae = np.abs(error).mean()
    rmse = np.sqrt(np.square(error).mean())
    denominator = np.maximum(np.abs(target), 1e-3)
    mape = (np.abs(error) / denominator).mean() * 100
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape)}
