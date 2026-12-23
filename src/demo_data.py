from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_demo_dataset(output_path: Path, rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = pd.DataFrame(
        {
            "pm25": rng.uniform(15, 250, rows),
            "pm10": rng.uniform(20, 320, rows),
            "no2": rng.uniform(5, 120, rows),
            "so2": rng.uniform(2, 80, rows),
            "co": rng.uniform(0.3, 3.5, rows),
            "o3": rng.uniform(10, 140, rows),
            "temperature": rng.uniform(10, 42, rows),
            "humidity": rng.uniform(20, 95, rows),
            "wind_speed": rng.uniform(1, 30, rows),
        }
    )

    # A simple synthetic formula so the starter project can train end-to-end.
    noise = rng.normal(0, 10, rows)
    df["aqi"] = (
        0.55 * df["pm25"]
        + 0.20 * df["pm10"]
        + 0.35 * df["no2"]
        + 0.15 * df["so2"]
        + 18 * df["co"]
        + 0.12 * df["o3"]
        + 0.10 * df["temperature"]
        + 0.08 * df["humidity"]
        - 0.90 * df["wind_speed"]
        + noise
    ).clip(lower=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
