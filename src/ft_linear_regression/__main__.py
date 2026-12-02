import argparse
import logging
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH
from .evaluate import run_evaluate
from .log import setup_logging
from .predict import parse_mileage, run_predict
from .train import run_train

logger = logging.getLogger("ft_linear_regression.cli")


def positive_float(raw: str) -> float:
    """Argparse type: parse a finite float strictly greater than 0."""
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from None
    if not (value > 0 and value != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return value


def positive_int(raw: str) -> int:
    """Argparse type: parse an integer greater than or equal to 1."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {raw!r}")
    return value


def mileage(raw: str) -> float:
    """Argparse type: parse a mileage with parse_mileage, reporting errors to argparse."""
    try:
        return parse_mileage(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def run_gui(args: argparse.Namespace) -> None:
    """Start the dashboard, importing the GUI lazily so Dash is only loaded when needed."""
    from .gui import run_gui as _run_gui

    _run_gui(args)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with the train, predict, evaluate and gui subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help=f"YAML config (default: {DEFAULT_CONFIG_PATH})")
    verbosity = common.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="only show warnings and errors")

    parser = argparse.ArgumentParser(prog="ft_linear_regression")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", parents=[common], help="fit theta0/theta1 with gradient descent")
    train.add_argument("--data", type=Path, help="dataset CSV (km,price)")
    train.add_argument("--dest", type=Path, help="where to save the model")
    train.add_argument("--learning-rate", type=positive_float)
    train.add_argument("--iterations", type=positive_int)
    train.set_defaults(func=run_train)

    predict = sub.add_parser("predict", parents=[common], help="estimate the price for a mileage")
    predict.add_argument("--model", type=Path, help="model file to load")
    predict.add_argument("--mileage", type=mileage, help="skip the interactive prompt")
    predict.set_defaults(func=run_predict)

    evaluate = sub.add_parser("evaluate", parents=[common], help="compute the precision of the model")
    evaluate.add_argument("--data", type=Path, help="dataset CSV (km,price)")
    evaluate.add_argument("--model", type=Path, help="model file to load")
    evaluate.set_defaults(func=run_evaluate)

    gui = sub.add_parser("gui", parents=[common], help="start the web dashboard")
    gui.add_argument("--host", default="127.0.0.1")
    gui.add_argument("--port", type=int, default=8050)
    gui.add_argument("--debug", action="store_true")
    gui.set_defaults(func=run_gui)

    return parser


def main() -> None:
    """CLI entry point: parse arguments, set up logging and run the chosen subcommand."""
    parser = build_parser()
    args = parser.parse_args()
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    setup_logging(level)
    try:
        args.func(args)
    except (OSError, ValueError) as error:
        logger.error("%s", error)
        logger.debug("traceback:", exc_info=True)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
