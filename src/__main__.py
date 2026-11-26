import argparse
from pathlib import Path
import sys
from .config import load_config

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ft_linear_regression")
    sub = parser.add_subparsers(dest="command")
    predict = sub.add_parser("predict")
    predict.add_argument("--data", type=Path)
    predict.add_argument("--dest", type=Path)
    predict.add_argument("--config", type=Path, default="config/default.yaml")

    train = sub.add_parser("train")
    train.add_argument("--model", type=Path)
    train.add_argument("--data", type=Path)
    train.add_argument("--dest", type=Path)
    train.add_argument("--config", type=Path, default="config/default.yaml")

    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    load_config()

    print(sub)
if __name__ == "__main__":
    main()