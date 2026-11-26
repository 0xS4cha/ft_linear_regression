import math
from dataclasses import dataclass

from .model import Model


@dataclass
class Metrics:
    r2: float
    rmse: float
    mae: float


def cost(model: Model, mileages: list[float], prices: list[float]) -> float:
    """J(theta) = 1/(2m) * sum((estimatePrice(x) - y)^2)"""
    m = len(mileages)
    return sum((model.estimate_price(x) - y) ** 2 for x, y in zip(mileages, prices)) / (2 * m)


def compute_metrics(model: Model, mileages: list[float], prices: list[float]) -> Metrics:
    m = len(mileages)
    errors = [model.estimate_price(x) - y for x, y in zip(mileages, prices)]
    mean_price = sum(prices) / m
    ss_res = sum(e * e for e in errors)
    ss_tot = sum((y - mean_price) ** 2 for y in prices)
    return Metrics(
        r2=1 - ss_res / ss_tot if ss_tot else 0.0,
        rmse=math.sqrt(ss_res / m),
        mae=sum(abs(e) for e in errors) / m,
    )
