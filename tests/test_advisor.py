def test_analyze_end_to_end(advisor, samples):
    for s in samples:
        r = advisor.analyze(s["crop"], s["readings"])
        assert r["summary"].startswith(s["crop"].title())
        assert len(r["actions"]) == min(4, len(r["flags"]))
        assert r["latency_ms"] >= 0


def test_action_text_comes_from_flagged_doc(advisor, samples):
    s = samples[2]  # chickpea heat + acidity
    r = advisor.analyze(s["crop"], s["readings"])
    by_cond = {a["condition"]: a for a in r["actions"]}
    assert by_cond["Heat stress"]["source"].startswith("heat_stress#")
    assert by_cond["Soil acidity"]["source"].startswith("soil_ph#")
    assert "lim" in by_cond["Soil acidity"]["action"].lower()


def test_ask_returns_sources(advisor):
    r = advisor.ask("drainage after heavy rain", k=2)
    assert len(r["sources"]) == 2
    assert r["provider"] == "template"


def test_artifact_written_on_first_use(advisor, tmp_settings):
    _ = advisor.bundle
    assert tmp_settings.model_path.exists()
