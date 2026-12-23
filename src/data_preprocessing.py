from __future__ import annotations

import pandas as pd

from src.config import FEATURE_COLUMNS, PROCESSED_DATA_PATH, RAW_DATA_PATH, TARGET_COLUMN
from src.demo_data import generate_demo_dataset


def load_raw_data() -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    return generate_demo_dataset(RAW_DATA_PATH)


def preprocess_data() -> pd.DataFrame:
    df = load_raw_data().copy()
    df.columns = [column.strip().lower() for column in df.columns]

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Expected columns: {required_columns}"
        )

    df = df[required_columns].drop_duplicates()

    for column in required_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.fillna(df.median(numeric_only=True))

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    return df
