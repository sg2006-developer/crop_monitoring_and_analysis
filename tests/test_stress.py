import pytest

from crop_advisor.profiles import build_profiles
from crop_advisor.stress import CONDITIONS, _severity, _status, analyze


def test_profiles_cover_all_crops(bundle):
    assert len(bundle.profiles) == 22
    p = bundle.profiles["rice"]["N"]
    assert p.p05 <= p.p25 <= p.median <= p.p75 <= p.p95
    assert p.spread > 0


def test_median_readings_are_healthy(bundle):
    for crop, prof in bundle.profiles.items():
        readings = {f: fp.median for f, fp in prof.items()}
        report = analyze(crop, readings, bundle.profiles)
        assert report.health_score == 100, crop
        assert report.status == "Healthy"
        assert report.flags == []


def test_low_nitrogen_and_drought_detected(bundle, samples):
    s = samples[1]
    report = analyze(s["crop"], s["readings"], bundle.profiles)
    conditions = {f.condition for f in report.flags}
    assert "Nitrogen deficiency" in conditions
    assert "Water deficit / drought stress" in conditions
    assert set(report.stress_types) == {"nutrient", "water"}
    assert report.status == "At risk"


def test_flags_sorted_by_severity_and_score_bounded(bundle, samples):
    s = samples[3]
    report = analyze(s["crop"], s["readings"], bundle.profiles)
    devs = [f.deviation for f in report.flags]
    assert devs == sorted(devs, reverse=True)
    assert 0 <= report.health_score < 50
    assert report.status == "Stressed"


def test_extreme_values_floor_score_at_zero(bundle):
    readings = {
        "N": 300,
        "P": 300,
        "K": 300,
        "temperature": 55,
        "humidity": 0,
        "ph": 14,
        "rainfall": 1000,
    }
    assert analyze("rice", readings, bundle.profiles).health_score == 0


def test_unknown_crop_raises(bundle, samples):
    with pytest.raises(KeyError):
        analyze("dragonfruit", samples[0]["readings"], bundle.profiles)


@pytest.mark.parametrize(
    "dev,expected",
    [
        (0.1, "mild"),
        (0.49, "mild"),
        (0.5, "moderate"),
        (1.49, "moderate"),
        (1.5, "severe"),
        (9, "severe"),
    ],
)
def test_severity_thresholds(dev, expected):
    assert _severity(dev) == expected


@pytest.mark.parametrize(
    "score,expected",
    [
        (100, "Healthy"),
        (80, "Healthy"),
        (79, "At risk"),
        (50, "At risk"),
        (49, "Stressed"),
        (0, "Stressed"),
    ],
)
def test_status_thresholds(score, expected):
    assert _status(score) == expected


def test_every_condition_points_to_existing_doc(advisor):
    docs = {c.doc_id for c in advisor.retriever.chunks}
    for (_, _), (_, _, doc_id) in CONDITIONS.items():
        assert doc_id in docs


def test_build_profiles_from_tiny_frame(df):
    tiny = df.groupby("label").head(5)
    profiles = build_profiles(tiny)
    assert set(profiles) == set(df["label"].unique())
