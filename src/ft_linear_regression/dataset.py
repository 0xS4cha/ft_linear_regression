from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

REQUIRED_COLUMNS = ["km", "price"]

type Array = NDArray[np.float64]


def load_dataset(path: str | Path) -> tuple[Array, Array]:
    """Load a km,price CSV and return (mileages, prices) as float arrays.

    Raises ValueError if the file is empty, malformed, misses a column or holds non-finite values.
    """
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except pd.errors.EmptyDataError:
        raise ValueError(f"{path}: empty dataset") from None
    except pd.errors.ParserError as error:
        raise ValueError(f"{path}: malformed CSV: {error}") from None

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")
    if df.empty:
        raise ValueError(f"{path}: empty dataset")

    try:
        values = df[REQUIRED_COLUMNS].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: invalid value: {error}") from None

    bad_rows = np.flatnonzero(~np.isfinite(values).all(axis=1))
    if bad_rows.size:
        row = int(bad_rows[0])
        raise ValueError(f"{path}:{row + 2}: non-finite value in {df.iloc[row].to_dict()}")

    return values[:, 0], values[:, 1]
