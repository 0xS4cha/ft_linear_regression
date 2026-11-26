from pathlib import Path
from dataclasses import dataclass, field
import yaml

@dataclass
class PathConfig:
    dataset_path: str = "data/data.csv"
    export_path: str = "data/export/data.csv"

@dataclass
class Config:
    path: PathConfig = field(default_factory=PathConfig)


def load_config(config_path: str | Path | None = None) -> Config:
    config = Config()
    path = Path(config_path) if config_path else Path("config/path.yaml")
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            raw_data = yaml.safe_load(file) or {}
            
        default = raw_data.get("default", {})
        config = Config(**{k: v for k, v in default.items() if hasattr(Config, k)})

    return config