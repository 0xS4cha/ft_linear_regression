import csv
from pathlib import Path

from ..model import Model


def load_dataset(path: str | Path) -> tuple[list[float], list[float]]:
    mileages: list[float] = []
    prices: list[float] = []
    with open(path, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            mileages.append(float(row["km"]))
            prices.append(float(row["price"]))
    if not mileages:
        raise ValueError(f"empty dataset: {path}")
    return mileages, prices


def gradient_descent(
    mileages: list[float],
    prices: list[float],
    learning_rate: float,
    iterations: int,
    history: list[float] | None = None,
) -> Model:
    m = len(mileages)
    km_min, km_max = min(mileages), max(mileages)
    km_range = (km_max - km_min) or 1.0
    xs = [(km - km_min) / km_range for km in mileages]

    model = Model()
    for _ in range(iterations):
        errors = [model.estimate_price(x) - y for x, y in zip(xs, prices)]
        if history is not None:
            history.append(sum(e * e for e in errors) / (2 * m))
        tmp_theta0 = learning_rate * (1 / m) * sum(errors)
        tmp_theta1 = learning_rate * (1 / m) * sum(e * x for e, x in zip(errors, xs))

        model.theta0 -= tmp_theta0
        model.theta1 -= tmp_theta1


    return Model(
        theta0=model.theta0 - model.theta1 * km_min / km_range,
        theta1=model.theta1 / km_range,
    )


def train(
    dataset_path: str | Path,
    model_path: str | Path,
    learning_rate: float,
    iterations: int,
) -> Model:
    mileages, prices = load_dataset(dataset_path)
    model = gradient_descent(mileages, prices, learning_rate, iterations)
    model.save(model_path)
    return model
