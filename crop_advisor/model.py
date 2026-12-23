"""Crop suitability model: which crops do these soil and weather conditions suit?

Training is reproducible (fixed seed). Several candidate classifiers are
compared with stratified 5-fold cross-validation on the training split; the
best by macro-F1 is refit and scored once on a held-out test split.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .data import FEATURES, TARGET
from .profiles import CropProfiles, build_profiles

log = logging.getLogger(__name__)
SEED = 42


def candidate_models(seed: int = SEED) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]
        ),
        "gaussian_nb": Pipeline([("clf", GaussianNB())]),
        "knn": Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(5))]),
        "random_forest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1))]
        ),
    }


@dataclass
class ModelBundle:
    pipeline: Pipeline
    profiles: CropProfiles
    classes: list[str]
    metrics: dict

    def predict_proba(self, readings: dict[str, float]) -> dict[str, float]:
        x = pd.DataFrame([[float(readings[f]) for f in FEATURES]], columns=FEATURES)
        probs = self.pipeline.predict_proba(x)[0]
        labels = self.pipeline.classes_
        return {str(c): float(p) for c, p in zip(labels, probs, strict=True)}

    def recommend(self, readings: dict[str, float], k: int = 3) -> list[dict]:
        probs = self.predict_proba(readings)
        top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [{"crop": c, "probability": round(p, 4)} for c, p in top]


def train_and_evaluate(df: pd.DataFrame, seed: int = SEED, test_size: float = 0.2) -> ModelBundle:
    x, y = df[FEATURES], df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    comparison: dict[str, dict] = {}
    for name, model in candidate_models(seed).items():
        scores = cross_validate(
            model, x_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=1
        )
        comparison[name] = {
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
        }
        log.info("%s: %s", name, comparison[name])

    best_name = max(comparison, key=lambda n: comparison[n]["cv_f1_macro_mean"])
    best = candidate_models(seed)[best_name].fit(x_train, y_train)

    start = time.perf_counter()
    y_pred = best.predict(x_test)
    latency_ms = (time.perf_counter() - start) * 1000 / len(x_test)

    # Robustness: add Gaussian noise (10% of each feature's std) to the test set,
    # to mimic cheap, noisy field sensors.
    rng = np.random.default_rng(seed)
    noisy = x_test + rng.normal(0, 0.10 * x_train.std().values, size=x_test.shape)
    noisy_acc = accuracy_score(y_test, best.predict(noisy))

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    per_class_f1 = {
        c: round(v["f1-score"], 4)
        for c, v in report.items()
        if isinstance(v, dict) and c in set(y.unique())
    }
    metrics = {
        "version": __version__,
        "seed": seed,
        "dataset_rows": int(len(df)),
        "n_classes": int(y.nunique()),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "model_comparison_cv5": comparison,
        "selected_model": best_name,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "test_accuracy_noisy_10pct": round(float(noisy_acc), 4),
        "per_class_f1": per_class_f1,
        "lowest_f1_classes": sorted(per_class_f1.items(), key=lambda kv: kv[1])[:3],
        "predict_latency_ms_per_row": round(latency_ms, 4),
    }
    # Healthy-range profiles use the training split only, so the test split stays unseen.
    profiles = build_profiles(pd.concat([x_train, y_train], axis=1))
    return ModelBundle(best, profiles, sorted(map(str, y.unique())), metrics)


def save_bundle(bundle: ModelBundle, model_path: Path, metrics_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(bundle.metrics, indent=2) + "\n")


def load_or_train(
    model_path: Path, data_path: Path, metrics_path: Path | None = None
) -> ModelBundle:
    """Load a trained bundle, or train one on the spot (takes a few seconds)."""
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            if isinstance(bundle, ModelBundle):
                return bundle
        except Exception as exc:  # corrupt or incompatible artefact
            log.warning("Could not load %s (%s); retraining", model_path, exc)
    from .data import load_dataset

    log.info("No model artefact at %s; training from %s", model_path, data_path)
    bundle = train_and_evaluate(load_dataset(data_path))
    try:
        save_bundle(bundle, model_path, metrics_path or model_path.with_suffix(".json"))
    except OSError as exc:  # read-only filesystem is fine, keep it in memory
        log.warning("Could not save model: %s", exc)
    return bundle
