import csv
import math
from pathlib import Path

REQUIRED_COLUMNS = ("km", "price")


def load_dataset(path: str | Path) -> tuple[list[float], list[float]]:
    mileages: list[float] = []
    prices: list[float] = []
    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")
        for row in reader:
            try:
                km, price = float(row["km"]), float(row["price"])
            except (TypeError, ValueError):
                raise ValueError(f"{path}:{reader.line_num}: invalid row {row}") from None
            if not (math.isfinite(km) and math.isfinite(price)):
                raise ValueError(f"{path}:{reader.line_num}: non-finite value in {row}")
            mileages.append(km)
            prices.append(price)
    if not mileages:
        raise ValueError(f"{path}: empty dataset")
    return mileages, prices
