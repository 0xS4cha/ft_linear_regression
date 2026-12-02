from dataclasses import dataclass

import numpy as np

from .dataset import Array
from .model import Model


@dataclass
class Metrics:
    """Precision of a model on a dataset: R², root mean squared error and mean absolute error."""

    r2: float
    rmse: float
    mae: float


def cost(model: Model, mileages: Array, prices: Array) -> float:
    """J(theta) = 1/(2m) * sum((estimatePrice(x) - y)^2)"""
    errors = model.estimate_price(mileages) - prices
    return float(errors @ errors) / (2 * len(mileages))


def compute_metrics(model: Model, mileages: Array, prices: Array) -> Metrics:
    """Compute R², RMSE and MAE of the model's predictions against prices."""
    errors = model.estimate_price(mileages) - prices
    ss_res = float(errors @ errors)
    ss_tot = float(((prices - prices.mean()) ** 2).sum())
    return Metrics(
        r2=1 - ss_res / ss_tot if ss_tot else 0.0,
        rmse=float(np.sqrt(ss_res / len(mileages))),
        mae=float(np.abs(errors).mean()),
    )
