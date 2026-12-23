import joblib

from crop_advisor.data import FEATURES
from crop_advisor.model import ModelBundle, load_or_train, save_bundle, train_and_evaluate


def test_dataset_shape(df):
    assert len(df) == 2200
    assert df["label"].nunique() == 22
    assert list(df.columns) == FEATURES + ["label"]


def test_metrics_are_strong_and_complete(bundle):
    m = bundle.metrics
    assert m["test_accuracy"] > 0.95
    assert m["test_f1_macro"] > 0.95
    assert m["test_accuracy_noisy_10pct"] > 0.9
    assert set(m["model_comparison_cv5"]) == {
        "logistic_regression",
        "gaussian_nb",
        "knn",
        "random_forest",
    }
    assert m["selected_model"] in m["model_comparison_cv5"]
    assert len(m["per_class_f1"]) == 22


def test_training_is_reproducible(df, bundle):
    again = train_and_evaluate(df)
    assert again.metrics["test_accuracy"] == bundle.metrics["test_accuracy"]
    assert again.metrics["selected_model"] == bundle.metrics["selected_model"]


def test_recommend_returns_sorted_probabilities(bundle, samples):
    rice = samples[0]["readings"]
    top = bundle.recommend(rice, k=3)
    assert top[0]["crop"] == "rice"
    probs = [t["probability"] for t in top]
    assert probs == sorted(probs, reverse=True)
    assert abs(sum(bundle.predict_proba(rice).values()) - 1) < 1e-6


def test_save_and_load_roundtrip(bundle, tmp_path):
    mp, metp = tmp_path / "m.joblib", tmp_path / "metrics.json"
    save_bundle(bundle, mp, metp)
    assert metp.exists()
    loaded = load_or_train(mp, tmp_path / "unused.csv")
    assert isinstance(loaded, ModelBundle)
    assert loaded.metrics == bundle.metrics


def test_corrupt_artifact_triggers_retrain(tmp_path):
    from crop_advisor.config import ROOT

    mp = tmp_path / "m.joblib"
    joblib.dump({"not": "a bundle"}, mp)
    b = load_or_train(mp, ROOT / "data" / "crop_recommendation.csv", tmp_path / "x.json")
    assert isinstance(b, ModelBundle)
