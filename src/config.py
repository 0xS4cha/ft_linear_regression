from pathlib import Path
from dataclasses import dataclass, field
import yaml


@dataclass
class PathConfig:
    dataset_path: str = "data/data.csv"
    export_path: str = "data/export/data.csv"
    model_path: str = "data/model.json"


@dataclass
class TrainingConfig:
    learning_rate: float = 0.1
    iterations: int = 10000


@dataclass
class Config:
    path: PathConfig = field(default_factory=PathConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def load_config(config_path: str | Path | None = None) -> Config:
    path = Path(config_path) if config_path else Path("config/default.yaml")
    if not path.exists():
        return Config()

    with open(path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    return Config(
        path=PathConfig(**raw.get("path", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
