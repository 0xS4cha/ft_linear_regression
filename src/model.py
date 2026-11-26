import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Model:
    theta0: float = 0.0
    theta1: float = 0.0

    def estimate_price(self, mileage: float) -> float:
        return self.theta0 + (self.theta1 * mileage)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump({"theta0": self.theta0, "theta1": self.theta1}, file, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        path = Path(path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return cls(theta0=float(data["theta0"]), theta1=float(data["theta1"]))
