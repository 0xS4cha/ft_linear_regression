import argparse
import logging
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import load_config
from .dataset import Array, load_dataset
from .metrics import cost
from .model import Model, TrainingMetadata

logger = logging.getLogger(__name__)


class DivergenceError(ValueError):
    pass


def validate_hyperparameters(learning_rate: object, iterations: object) -> None:
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(f"learning rate must be a finite number > 0, got {learning_rate!r}")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError(f"iterations must be an integer >= 1, got {iterations!r}")


def gradient_descent(
    mileages: Array,
    prices: Array,
    learning_rate: float,
    iterations: int,
    history: list[float] | None = None,
) -> Model:
    """Fit theta0/theta1 on raw mileages. Raises DivergenceError if the parameters blow up."""
    validate_hyperparameters(learning_rate, iterations)
    m = len(mileages)
    km_min, km_max = float(mileages.min()), float(mileages.max())
    km_range = (km_max - km_min) or 1.0
    xs = (mileages - km_min) / km_range

    model = Model()
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(iterations):
            errors = model.estimate_price(xs) - prices
            if history is not None:
                history.append(float(errors @ errors) / (2 * m))
            tmp_theta0 = learning_rate * errors.mean()
            tmp_theta1 = learning_rate * float(errors @ xs) / m

            model.theta0 = float(model.theta0 - tmp_theta0)
            model.theta1 = float(model.theta1 - tmp_theta1)
            if not model.is_finite():
                raise DivergenceError(
                    f"gradient descent diverged at iteration {i + 1}: lower the learning rate"
                )

    return Model(
        theta0=model.theta0 - model.theta1 * km_min / km_range,
        theta1=model.theta1 / km_range,
    )


def fit(
    mileages: Array,
    prices: Array,
    learning_rate: float,
    iterations: int,
    dataset_path: str | Path,
    history: list[float] | None = None,
) -> Model:
    """Run gradient descent and attach the training metadata to the resulting model."""
    model = gradient_descent(mileages, prices, learning_rate, iterations, history)
    model.metadata = TrainingMetadata(
        learning_rate=learning_rate,
        iterations=iterations,
        final_cost=cost(model, mileages, prices),
        dataset_path=str(dataset_path),
        samples=len(mileages),
        mileage_min=float(mileages.min()),
        mileage_max=float(mileages.max()),
        trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return model


def _pick[T](cli_value: T | None, config_value: T) -> T:
    return cli_value if cli_value is not None else config_value


def run_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    dataset_path = _pick(args.data, config.path.dataset_path)
    model_path = _pick(args.dest, config.path.model_path)
    learning_rate = _pick(args.learning_rate, config.training.learning_rate)
    iterations = _pick(args.iterations, config.training.iterations)
    validate_hyperparameters(learning_rate, iterations)

    mileages, prices = load_dataset(dataset_path)
    model = fit(mileages, prices, learning_rate, iterations, dataset_path)
    model.save(model_path)
    logger.info(f"theta0 = {model.theta0}")
    logger.info(f"theta1 = {model.theta1}")
    logger.info(f"cost   = {model.metadata.final_cost:.2f}")
    logger.info(f"saved to {model_path}")
