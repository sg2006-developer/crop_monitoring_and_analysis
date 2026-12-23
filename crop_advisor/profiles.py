"""Per-crop "healthy" profiles learned from the dataset.

For each crop and feature we keep robust statistics (5th/25th/50th/75th/95th
percentiles). The 5th-95th percentile band is treated as the acceptable range
for that crop; values outside it are flagged by the stress analyser.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import FEATURES, TARGET


@dataclass(frozen=True)
class FeatureProfile:
    p05: float
    p25: float
    median: float
    p75: float
    p95: float

    @property
    def spread(self) -> float:
        """Scale used to express how far outside the band a value is."""
        iqr = self.p75 - self.p25
        band = self.p95 - self.p05
        return max(iqr, band / 4, 1e-6)


CropProfiles = dict[str, dict[str, FeatureProfile]]


def build_profiles(df: pd.DataFrame) -> CropProfiles:
    profiles: CropProfiles = {}
    for crop, group in df.groupby(TARGET):
        q = group[FEATURES].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        profiles[str(crop)] = {
            f: FeatureProfile(
                p05=float(q.loc[0.05, f]),
                p25=float(q.loc[0.25, f]),
                median=float(q.loc[0.5, f]),
                p75=float(q.loc[0.75, f]),
                p95=float(q.loc[0.95, f]),
            )
            for f in FEATURES
        }
    return profiles
