import numpy as np
import pandas as pd
from pathlib import Path

REQUIRED_COLUMNS = ["km", "price"]


def load_dataset(path: str | Path) -> tuple[list[float], list[float]]:
    df = pd.read_csv(path, encoding="utf-8")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")

    if df.empty:
        raise ValueError(f"{path}: empty dataset")

    df = df[REQUIRED_COLUMNS]

    try:
        df = df.astype(float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{path}: invalid value: {e}") from None

    bad = ~np.isfinite(df).all(axis=1)
    if bad.any():
        line = bad.idxmax() + 2
        raise ValueError(f"{path}:{line}: non-finite value in {df.loc[bad.idxmax()].to_dict()}")

    return df["km"].tolist(), df["price"].tolist()