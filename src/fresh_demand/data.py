"""Loading FreshRetailNet-50K and splitting it by time."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HF_BASE = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data"
SPLITS = ("train", "eval")

# Business hours used by the dataset for stockout counting: 6:00-22:00 -> hour indices 6..21.
OPEN_HOURS = slice(6, 22)

SERIES_KEYS = ["store_id", "product_id"]
CATEGORICAL = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
]


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    path = Path(data_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/download_data.py first.")
    df = pd.read_parquet(path)
    df["dt"] = pd.to_datetime(df["dt"])
    df["split"] = split
    return df


def load_all(data_dir: Path) -> pd.DataFrame:
    """Train (90 days) and eval (7 days) concatenated and sorted by series and date."""
    df = pd.concat([load_split(data_dir, s) for s in SPLITS], ignore_index=True)
    df = df.sort_values(SERIES_KEYS + ["dt"]).reset_index(drop=True)
    return df


def hourly_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Hourly sales (n, 24) and stockout flags (n, 24); flag 1 means out of stock."""
    sales = np.stack(df["hours_sale"].to_numpy()).astype(np.float32)
    stock = np.stack(df["hours_stock_status"].to_numpy()).astype(np.int8)
    return sales, stock
