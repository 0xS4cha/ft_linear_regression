import argparse
import math
import sys
from pathlib import Path

from .config import load_config
from .model import Model


def parse_mileage(raw: str) -> float:
    """Parse a mileage, raising ValueError if it is not a finite number >= 0."""
    try:
        mileage = float(raw)
    except ValueError:
        raise ValueError(f"invalid mileage: {raw!r}") from None
    if not math.isfinite(mileage) or mileage < 0:
        raise ValueError(f"mileage must be a finite number >= 0, got {raw!r}")
    return mileage


def read_mileage() -> float:
    while True:
        try:
            raw = input("Enter a mileage (km): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)
        try:
            return parse_mileage(raw)
        except ValueError as error:
            print(error, file=sys.stderr)


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def run_predict(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = Path(args.model or config.path.model_path)

    if not model_path.exists():
        warn(f"no model found at {model_path}, using theta0 = theta1 = 0 (run train first)")
    model = Model.load(model_path)
    mileage = args.mileage if args.mileage is not None else read_mileage()
    price = model.estimate_price(mileage)
    print(f"Estimated price: {price:.2f}")

    meta = model.metadata
    if meta is not None and not model.in_training_range(mileage):
        warn(
            f"{mileage:g} km is outside the training range "
            f"[{meta.mileage_min:g}, {meta.mileage_max:g}] km, the estimate is an extrapolation"
        )
    if price < 0:
        warn("negative price: the linear model is not meaningful at this mileage")
