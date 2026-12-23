import json

import pytest
from fastapi.testclient import TestClient

from crop_advisor.advisor import Advisor
from crop_advisor.config import ROOT, Settings
from crop_advisor.data import load_dataset
from crop_advisor.model import train_and_evaluate


@pytest.fixture(scope="session")
def df():
    return load_dataset(ROOT / "data" / "crop_recommendation.csv")


@pytest.fixture(scope="session")
def bundle(df):
    return train_and_evaluate(df)


@pytest.fixture(scope="session")
def samples():
    return json.loads((ROOT / "data" / "sample_readings.json").read_text())


@pytest.fixture(scope="session")
def tmp_settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    return Settings(
        model_path=d / "model.joblib", metrics_path=d / "metrics.json", llm_provider="template"
    )


@pytest.fixture(scope="session")
def advisor(tmp_settings):
    return Advisor(tmp_settings)


@pytest.fixture(scope="session")
def client(tmp_settings, monkeypatch_session):
    monkeypatch_session.setenv("CROP_MODEL_PATH", str(tmp_settings.model_path))
    monkeypatch_session.setenv("CROP_METRICS_PATH", str(tmp_settings.metrics_path))
    monkeypatch_session.setenv("LLM_PROVIDER", "template")
    from crop_advisor.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def monkeypatch_session():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()
