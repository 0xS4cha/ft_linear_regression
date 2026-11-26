import argparse
from pathlib import Path
import sys

from .train.index import run_train
from .predict.index import run_predict
from .gui.index import run_gui

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ft_linear_regression")
    sub = parser.add_subparsers(dest="command")
    predict = sub.add_parser("predict")
    predict.add_argument("--model", type=Path, help="theta0/theta1 file to load")
    predict.add_argument("--mileage", type=int, help="mileage to predict the price")
    predict.add_argument("--config", type=Path, default="config/default.yaml")

    train_parser = sub.add_parser("train")
    train_parser.add_argument("--model", type=Path)
    train_parser.add_argument("--data", type=Path, help="dataset CSV (km,price)")
    train_parser.add_argument("--dest", type=Path, help="where to save theta0/theta1")
    train_parser.add_argument("--learning-rate", type=float)
    train_parser.add_argument("--iterations", type=int)
    train_parser.add_argument("--config", type=Path, default="config/default.yaml")

    gui = sub.add_parser("gui")
    gui.add_argument("--config", type=Path, default="config/default.yaml")
    gui.add_argument("--host", default="127.0.0.1")
    gui.add_argument("--port", type=int, default=8050)
    gui.add_argument("--debug", action="store_true")

    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "train":
        run_train(args)
    elif args.command == "predict":
        run_predict(args)
    elif args.command == "gui":
        run_gui(args)
    else:
        print(f"{args.command}: not implemented yet", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
