import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import overload

from .dataset import Array


@dataclass
class TrainingMetadata:
    """How a model was produced. Not needed to predict, only to inform the user."""

    learning_rate: float
    iterations: int
    final_cost: float
    dataset_path: str
    samples: int
    mileage_min: float
    mileage_max: float
    trained_at: str


@dataclass
class Model:
    """Linear model price = theta0 + theta1 * mileage, with optional training metadata."""

    theta0: float = 0.0
    theta1: float = 0.0
    metadata: TrainingMetadata | None = None

    @overload
    def estimate_price(self, mileage: float) -> float: ...
    @overload
    def estimate_price(self, mileage: Array) -> Array: ...
    def estimate_price(self, mileage: float | Array) -> float | Array:
        """Return theta0 + theta1 * mileage, for a scalar or element-wise for an array."""
        return self.theta0 + (self.theta1 * mileage)

    def is_finite(self) -> bool:
        """Tell whether both parameters are finite numbers."""
        return math.isfinite(self.theta0) and math.isfinite(self.theta1)

    def in_training_range(self, mileage: float) -> bool:
        """Tell whether mileage lies within the training data range (always true without metadata)."""
        if self.metadata is None:
            return True
        return self.metadata.mileage_min <= mileage <= self.metadata.mileage_max

    def save(self, path: str | Path) -> None:
        """Write the model as JSON to path atomically.

        Raises ValueError if the parameters are not finite.
        """
        if not self.is_finite():
            raise ValueError("refusing to save a model with non-finite parameters")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict = {"theta0": self.theta0, "theta1": self.theta1}
        if self.metadata is not None:
            data["metadata"] = asdict(self.metadata)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> Model:
        """Load a model, or return the untrained model (0, 0) if the file is missing."""
        path = Path(path)
        if not path.exists():
            return cls()
        try:
            with open(path, encoding="utf-8") as file:
                data = json.load(file)
            model = cls(theta0=float(data["theta0"]), theta1=float(data["theta1"]))
            if data.get("metadata") is not None:
                model.metadata = TrainingMetadata(**data["metadata"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"invalid model file {path}: {error!r}") from error
        if not model.is_finite():
            raise ValueError(f"invalid model file {path}: non-finite parameters")
        return model
