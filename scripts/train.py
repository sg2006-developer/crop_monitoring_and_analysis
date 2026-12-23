"""Train the crop suitability model and write artifacts/ + reports/metrics.json."""

import json
import logging

from crop_advisor.config import get_settings
from crop_advisor.data import load_dataset
from crop_advisor.model import save_bundle, train_and_evaluate

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = get_settings()
    bundle = train_and_evaluate(load_dataset(s.data_path))
    save_bundle(bundle, s.model_path, s.metrics_path)
    m = bundle.metrics
    print(
        json.dumps(
            {
                k: m[k]
                for k in (
                    "selected_model",
                    "test_accuracy",
                    "test_f1_macro",
                    "test_accuracy_noisy_10pct",
                    "lowest_f1_classes",
                )
            },
            indent=2,
        )
    )
    print(f"Saved model to {s.model_path} and metrics to {s.metrics_path}")
