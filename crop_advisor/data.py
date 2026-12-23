"""Dataset loading and the sensor-reading schema shared by every component."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURES: list[str] = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

# Human-readable metadata for each feature.
FEATURE_INFO: dict[str, dict[str, str]] = {
    "N": {"name": "Nitrogen", "unit": "kg/ha", "group": "nutrient"},
    "P": {"name": "Phosphorus", "unit": "kg/ha", "group": "nutrient"},
    "K": {"name": "Potassium", "unit": "kg/ha", "group": "nutrient"},
    "temperature": {"name": "Temperature", "unit": "°C", "group": "temperature"},
    "humidity": {"name": "Relative humidity", "unit": "%", "group": "water"},
    "ph": {"name": "Soil pH", "unit": "", "group": "soil"},
    "rainfall": {"name": "Rainfall", "unit": "mm", "group": "water"},
}

# Physically plausible bounds, used for input validation (not for scoring).
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0, 300),
    "P": (0, 300),
    "K": (0, 300),
    "temperature": (-10, 55),
    "humidity": (0, 100),
    "ph": (0, 14),
    "rainfall": (0, 1000),
}


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset {path} is missing columns: {sorted(missing)}")
    return df[FEATURES + [TARGET]].dropna().reset_index(drop=True)
