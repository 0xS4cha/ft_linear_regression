import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config/default.yaml")


@dataclass
class PathConfig:
    """File locations for the dataset and the trained model."""

    dataset_path: str = "data/data.csv"
    model_path: str = "data/model.json"


@dataclass
class TrainingConfig:
    """Gradient descent hyperparameters."""

    learning_rate: float = 0.1
    iterations: int = 10000


@dataclass
class Config:
    """Full application configuration, as loaded from the YAML file."""

    path: PathConfig = field(default_factory=PathConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _build_section[T](cls: type[T], name: str, raw: Any, source: Path) -> T:
    """Build a config section dataclass from its raw YAML mapping.

    Raises ValueError on a non-mapping section, unknown keys or wrongly typed values.
    """
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: section '{name}' must be a mapping")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(
            f"{source}: unknown key(s) in '{name}': {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(allowed))})"
        )
    for f in fields(cls):
        if f.name in raw:
            _check_type(raw[f.name], f.type, f"{source}: '{name}.{f.name}'")
    return cls(**raw)


def _check_type(value: Any, expected: Any, where: str) -> None:
    """Raise ValueError if value is not of the expected type (ints are accepted as floats, bools never)."""
    if expected is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = isinstance(value, expected) and not isinstance(value, bool)
    if not ok:
        raise ValueError(
            f"{where} must be of type {expected.__name__}, got {type(value).__name__} {value!r}"
        )


def load_config(config_path: str | Path | None = None) -> Config:
    """Load the YAML config at config_path, or the default one if it exists.

    Falls back to built-in defaults when no path is given and the default file is missing.
    Raises FileNotFoundError if an explicit path does not exist, ValueError if the file is invalid.
    """
    if config_path is None:
        path = DEFAULT_CONFIG_PATH
        if not path.exists():
            logger.debug("no %s, using built-in defaults", path)
            return Config()
    else:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"config file not found: {path}")

    try:
        with open(path, encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")

    unknown = sorted(set(raw) - {"path", "training"})
    if unknown:
        raise ValueError(f"{path}: unknown section(s): {', '.join(unknown)}")

    logger.debug("loaded config from %s", path)
    return Config(
        path=_build_section(PathConfig, "path", raw.get("path"), path),
        training=_build_section(TrainingConfig, "training", raw.get("training"), path),
    )
