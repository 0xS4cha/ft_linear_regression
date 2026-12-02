import argparse
import logging
import math
import sys
from pathlib import Path

from .config import load_config
from .model import Model

logger = logging.getLogger(__name__)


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
    """Prompt for a mileage until a valid one is entered; exit on EOF or Ctrl-C."""
    while True:
        try:
            raw = input("Enter a mileage (km): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)
        try:
            return parse_mileage(raw)
        except ValueError as error:
            logger.error("%s", error)


def run_predict(args: argparse.Namespace) -> None:
    """Run the predict subcommand: print the estimated price for a mileage and warn on extrapolation."""
    config = load_config(args.config)
    model_path = Path(args.model or config.path.model_path)

    if not model_path.exists():
        logger.warning("no model found at %s, using theta0 = theta1 = 0 (run train first)", model_path)
    model = Model.load(model_path)
    mileage = args.mileage if args.mileage is not None else read_mileage()
    price = model.estimate_price(mileage)
    print(f"Estimated price: {price:.2f}", flush=True)

    meta = model.metadata
    if meta is not None and not model.in_training_range(mileage):
        logger.warning(
            "%g km is outside the training range [%g, %g] km, the estimate is an extrapolation",
            mileage, meta.mileage_min, meta.mileage_max,
        )
    if price < 0:
        logger.warning("negative price: the linear model is not meaningful at this mileage")
