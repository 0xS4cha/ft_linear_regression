import argparse
import logging
from pathlib import Path

from .config import load_config
from .dataset import load_dataset
from .metrics import compute_metrics, cost
from .model import Model

logger = logging.getLogger(__name__)


def run_evaluate(args: argparse.Namespace) -> None:
    """Run the evaluate subcommand: print the model parameters and its precision on the dataset."""
    config = load_config(args.config)
    dataset_path = args.data or config.path.dataset_path
    model_path = Path(args.model or config.path.model_path)

    if not model_path.exists():
        logger.warning("no model found at %s, using theta0 = theta1 = 0 (run train first)", model_path)
    model = Model.load(model_path)
    mileages, prices = load_dataset(dataset_path)
    logger.info("evaluating %s on %d samples from %s", model_path, len(mileages), dataset_path)

    metrics = compute_metrics(model, mileages, prices)
    print(f"theta0 : {model.theta0:.6f}")
    print(f"theta1 : {model.theta1:.6f}")
    print(f"cost   : {cost(model, mileages, prices):.2f}")
    print(f"R²     : {metrics.r2:.4f}")
    print(f"RMSE   : {metrics.rmse:.2f}")
    print(f"MAE    : {metrics.mae:.2f}", flush=True)
