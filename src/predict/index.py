import argparse
import sys

from ..config import load_config
from ..model import Model


def read_mileage() -> float:
    while True:
        try:
            raw = input("Enter a mileage (km): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)
        try:
            mileage = float(raw)
        except ValueError:
            print(f"invalid mileage: {raw!r}", file=sys.stderr)
            continue
        if mileage < 0 or mileage != mileage or mileage == float("inf"):
            print("mileage must be a finite positive number", file=sys.stderr)
            continue
        return mileage


def run_predict(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = args.model or config.path.model_path

    model = Model.load(model_path)
    mileage = args.mileage if isinstance(args.mileage, int) else read_mileage()
    print(f"Estimated price: {model.estimate_price(mileage):.2f}")
