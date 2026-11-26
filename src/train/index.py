import argparse
from ..config import load_config
from ..train.model import train

def run_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    dataset_path = args.data or config.path.dataset_path
    model_path = args.dest or config.path.model_path
    learning_rate = args.learning_rate or config.training.learning_rate
    iterations = args.iterations or config.training.iterations

    model = train(dataset_path, model_path, learning_rate, iterations)
    print(f"theta0 = {model.theta0}")
    print(f"theta1 = {model.theta1}")
    print(f"saved to {model_path}")
