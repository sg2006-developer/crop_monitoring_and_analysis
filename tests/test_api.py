MAIZE = {"N": 35, "P": 48, "K": 20, "temperature": 24, "humidity": 60, "ph": 6.3, "rainfall": 40}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["crops"] == 22 and body["llm_provider"] == "template"
    assert "x-process-time-ms" in r.headers


def test_crops_samples_metrics(client):
    assert "rice" in client.get("/crops").json()["crops"]
    assert len(client.get("/samples").json()) == 4
    assert client.get("/metrics").json()["test_accuracy"] > 0.95


def test_analyze_stressed_field(client):
    r = client.post("/analyze", json={"crop": "Maize", "readings": MAIZE})
    assert r.status_code == 200
    body = r.json()
    assert body["crop"] == "maize"
    assert body["status"] == "At risk"
    assert {a["condition"] for a in body["actions"]} >= {"Nitrogen deficiency"}
    assert all(a["source"] for a in body["actions"])
    assert {s["chunk_id"] for s in body["sources"]} == {a["source"] for a in body["actions"]}
    assert len(body["suitability"]["top_crops"]) == 3
    assert "extension" in body["disclaimer"]


def test_analyze_healthy_field(client, samples):
    s = samples[0]
    body = client.post("/analyze", json={"crop": s["crop"], "readings": s["readings"]}).json()
    assert body["health_score"] == 100 and body["actions"] == []


def test_analyze_unknown_crop(client):
    r = client.post("/analyze", json={"crop": "dragonfruit", "readings": MAIZE})
    assert r.status_code == 422
    assert "Unknown crop" in r.json()["detail"]


def test_analyze_validation(client):
    bad = {**MAIZE, "ph": 15}
    assert client.post("/analyze", json={"crop": "maize", "readings": bad}).status_code == 422
    missing = {k: v for k, v in MAIZE.items() if k != "N"}
    assert client.post("/analyze", json={"crop": "maize", "readings": missing}).status_code == 422


def test_recommend(client):
    r = client.post("/recommend", json={"readings": MAIZE, "k": 5})
    assert r.status_code == 200 and len(r.json()["top_crops"]) == 5
    assert client.post("/recommend", json={"readings": MAIZE, "k": 0}).status_code == 422


def test_ask(client):
    r = client.post("/ask", json={"question": "how much lime for acidic soil?"})
    body = r.json()
    assert r.status_code == 200
    assert body["provider"] == "template"
    assert body["sources"][0]["doc_id"] == "soil_ph"
    assert "[1]" in body["answer"]


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
