"""Data Analysis Agent + Crop Risk Detection Agent (deterministic, explainable).

Each reading is compared with the crop's healthy band (5th-95th percentile of
that crop in the dataset). Out-of-band values become *flags* with a severity
and a stress type (nutrient / water / temperature / soil). Flags are combined
into a 0-100 health score with a simple, documented penalty table.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .data import FEATURE_INFO, FEATURES
from .profiles import CropProfiles

# (feature, direction) -> (condition label, retrieval query, knowledge doc to search)
CONDITIONS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("N", "low"): ("Nitrogen deficiency", "correcting low nitrogen split urea", "nitrogen"),
    ("N", "high"): ("Excess nitrogen", "excess nitrogen lodging reduce", "nitrogen"),
    ("P", "low"): ("Phosphorus deficiency", "correcting low phosphorus basal DAP", "phosphorus"),
    ("P", "high"): ("Excess phosphorus", "excess phosphorus zinc lock-up", "phosphorus"),
    ("K", "low"): ("Potassium deficiency", "correcting low potassium potash MOP", "potassium"),
    ("K", "high"): ("Excess potassium", "excess potassium magnesium antagonism", "potassium"),
    ("temperature", "low"): ("Cold stress", "reducing cold damage frost irrigation", "cold_stress"),
    ("temperature", "high"): ("Heat stress", "reducing heat damage irrigate mulch", "heat_stress"),
    ("humidity", "low"): ("Low humidity / moisture stress", "low humidity dry air", "water_stress"),
    ("humidity", "high"): (
        "High humidity / disease risk",
        "preventive measures airflow",
        "humidity_disease",
    ),
    ("ph", "low"): ("Soil acidity", "acidic soil low pH liming", "soil_ph"),
    ("ph", "high"): ("Soil alkalinity", "alkaline sodic soil high pH gypsum", "soil_ph"),
    ("rainfall", "low"): (
        "Water deficit / drought stress",
        "managing low rainfall drought irrigation",
        "water_stress",
    ),
    ("rainfall", "high"): (
        "Excess water / waterlogging",
        "managing heavy rainfall drainage",
        "waterlogging",
    ),
}

SEVERITY_PENALTY = {"mild": 8, "moderate": 18, "severe": 30}


@dataclass(frozen=True)
class Flag:
    feature: str
    name: str
    value: float
    unit: str
    direction: str  # "low" | "high"
    healthy_min: float
    healthy_max: float
    deviation: float  # distance outside the band, in units of the crop's spread
    severity: str  # "mild" | "moderate" | "severe"
    stress_type: str  # "nutrient" | "water" | "temperature" | "soil"
    condition: str
    keywords: str
    doc_id: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class HealthReport:
    crop: str
    health_score: int
    status: str
    stress_types: list[str]
    flags: list[Flag]
    in_range: list[str]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = [f.to_dict() for f in self.flags]
        return d


def _severity(deviation: float) -> str:
    if deviation < 0.5:
        return "mild"
    if deviation < 1.5:
        return "moderate"
    return "severe"


def _status(score: int) -> str:
    if score >= 80:
        return "Healthy"
    if score >= 50:
        return "At risk"
    return "Stressed"


def analyze(crop: str, readings: dict[str, float], profiles: CropProfiles) -> HealthReport:
    if crop not in profiles:
        raise KeyError(f"Unknown crop '{crop}'. Known crops: {sorted(profiles)}")
    profile = profiles[crop]
    flags: list[Flag] = []
    in_range: list[str] = []
    for feature in FEATURES:
        value = float(readings[feature])
        fp = profile[feature]
        if value < fp.p05:
            direction, gap = "low", fp.p05 - value
        elif value > fp.p95:
            direction, gap = "high", value - fp.p95
        else:
            in_range.append(feature)
            continue
        deviation = gap / fp.spread
        info = FEATURE_INFO[feature]
        condition, keywords, doc_id = CONDITIONS[(feature, direction)]
        flags.append(
            Flag(
                feature=feature,
                name=info["name"],
                value=value,
                unit=info["unit"],
                direction=direction,
                healthy_min=round(fp.p05, 2),
                healthy_max=round(fp.p95, 2),
                deviation=round(deviation, 3),
                severity=_severity(deviation),
                stress_type=info["group"],
                condition=condition,
                keywords=keywords,
                doc_id=doc_id,
            )
        )
    flags.sort(key=lambda f: f.deviation, reverse=True)
    score = max(0, 100 - sum(SEVERITY_PENALTY[f.severity] for f in flags))
    stress_types = sorted({f.stress_type for f in flags})
    return HealthReport(
        crop=crop,
        health_score=score,
        status=_status(score),
        stress_types=stress_types,
        flags=flags,
        in_range=in_range,
    )
