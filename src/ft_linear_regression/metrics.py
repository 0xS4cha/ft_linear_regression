from dataclasses import dataclass

import numpy as np

from .dataset import Array
from .model import Model


@dataclass
class Metrics:
    r2: float
    rmse: float
    mae: float


def cost(model: Model, mileages: Array, prices: Array) -> float:
    """J(theta) = 1/(2m) * sum((estimatePrice(x) - y)^2)"""
    errors = model.estimate_price(mileages) - prices
    return float(errors @ errors) / (2 * len(mileages))


def compute_metrics(model: Model, mileages: Array, prices: Array) -> Metrics:
    errors = model.estimate_price(mileages) - prices
    ss_res = float(errors @ errors)
    ss_tot = float(((prices - prices.mean()) ** 2).sum())
    return Metrics(
        r2=1 - ss_res / ss_tot if ss_tot else 0.0,
        rmse=float(np.sqrt(ss_res / len(mileages))),
        mae=float(np.abs(errors).mean()),
    )
