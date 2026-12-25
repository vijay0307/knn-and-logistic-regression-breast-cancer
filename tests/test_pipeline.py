"""End-to-end check: train -> serve -> predict -> feedback -> monitor."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    art = tmp / "artifacts"
    subprocess.run([sys.executable, str(ROOT / "train.py"), "--out", str(art)], check=True, capture_output=True)
    return art, tmp / "predictions.db"


@pytest.fixture(scope="module")
def client(env):
    art, db = env
    import os
    os.environ["ARTIFACT_DIR"], os.environ["PREDICTION_DB"] = str(art), str(db)
    from app.main import app
    with TestClient(app) as c:
        yield c


def _records(n, scale=1.0):
    d = load_breast_cancer()
    X = pd.DataFrame(d.data, columns=d.feature_names).sample(n, replace=True, random_state=1)
    labels = [d.target_names[i] for i in d.target[X.index]]
    return (X * scale).to_dict("records"), labels


def test_trained_model_is_good(env):
    meta = json.loads((env[0] / "metadata.json").read_text())
    assert meta["test_metrics"]["accuracy"] > 0.9


def test_health_and_validation(client):
    assert client.get("/health").json()["model_loaded"]
    assert client.post("/predict", json={"records": [{"foo": 1}]}).status_code == 422


def test_predict_feedback_monitor(client, env):
    from monitoring.monitor import run
    recs, labels = _records(120)
    res = client.post("/predict", json={"records": recs}).json()["results"]
    assert {r["prediction"] for r in res} <= {"malignant", "benign"}
    for r, y in zip(res, labels):
        assert client.post("/feedback", json={"prediction_id": r["prediction_id"], "actual": y}).status_code == 200
    assert b"predict_latency_seconds" in client.get("/metrics").content

    report = run(env[0], env[1], days=1)
    assert report["performance"]["live"]["accuracy"] > 0.9
    assert not any(a.startswith("Feature drift") for a in report["alerts"])

    drifted, _ = _records(200, scale=1.6)
    client.post("/predict", json={"records": drifted})
    report = run(env[0], env[1], days=1)
    assert any(a.startswith("Feature drift") for a in report["alerts"])


def test_ui_endpoints(client):
    assert "Classifier Console" in client.get("/").text
    s = client.get("/sample").json()
    assert s["actual"] in {"malignant", "benign"} and len(s["features"]) == 30
    assert client.post("/predict", json={"records": [s["features"]]}).status_code == 200
    assert "alerts" in client.get("/monitoring?days=1").json()


def test_alert_lifecycle(env, tmp_path, monkeypatch):
    """Drift fires once, a failed delivery is retried, and normal traffic resolves it."""
    import app.alerting as alerting
    from app.main import app
    monkeypatch.setenv("ARTIFACT_DIR", str(env[0]))
    monkeypatch.setenv("PREDICTION_DB", str(tmp_path / "p.db"))
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "http://hook.test")
    monkeypatch.setenv("DEMO_MODE", "1")
    sent, broken = [], [True]

    def fake_post(url, json, timeout):
        if broken[0]:
            raise ConnectionError
        sent.append(json["text"])
        return alerting.httpx.Response(200, request=alerting.httpx.Request("POST", url))

    monkeypatch.setattr(alerting.httpx, "post", fake_post)
    with TestClient(app) as c:
        def sim(drift):
            return c.post("/simulate", json={"drift": drift}).json()

        assert sim(1.0)["open"] == []
        keys = {a["key"] for a in sim(1.5)["open"]}
        assert {"feature_drift:mean radius", "performance:recall_malignant"} <= keys or \
               {"feature_drift:mean radius", "performance:accuracy"} <= keys
        assert sent == []                       # webhook down
        broken[0] = False
        n_events = len(c.get("/alerts").json()["events"])
        after = sim(1.5)
        assert len(sent) == 1 and "CRITICAL" in sent[0]     # retried, as one message
        assert all(e["delivered"] for e in after["events"])
        assert len(after["events"]) <= n_events + 6         # persistent alerts are not re-fired
        assert sim(1.0)["open"] == []
        assert "RESOLVED" in sent[-1]

        for _ in range(20):
            c.post("/predict", json={"records": [{"foo": 1}]})
        assert "service:errors" in {a["key"] for a in app_check()["open"]}


def app_check():
    from app.main import state
    return state["alerter"].check()


def test_simulate_is_off_by_default(client):
    assert client.post("/simulate", json={}).status_code == 404


def test_text_labels_and_categories(tmp_path):
    """A bank.csv-like file: yes/no target, text columns, ';' separator."""
    import numpy as np
    from monitoring.monitor import run
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"age": rng.integers(18, 80, n), "balance": rng.normal(1400, 900, n).round(),
                       "job": rng.choice(["admin.", "services", "student"], n), "duration": rng.integers(5, 900, n)})
    df["y"] = np.where(df["balance"] + rng.normal(0, 200, n) > 2200, "yes", "no")
    df.to_csv(tmp_path / "bank.csv", sep=";", index=False)
    art, db = tmp_path / "art", tmp_path / "p.db"
    subprocess.run([sys.executable, str(ROOT / "train.py"), "--csv", str(tmp_path / "bank.csv"), "--sep", ";",
                    "--target", "y", "--drop", "duration", "--out", str(art)], check=True, capture_output=True)
    meta = json.loads((art / "metadata.json").read_text())
    assert "duration" not in meta["features"]
    assert meta["classes"] == ["no", "yes"] and "recall_no" in meta["test_metrics"]
    from app.main import app
    import os
    from unittest.mock import patch
    with patch.dict(os.environ, {"ARTIFACT_DIR": str(art), "PREDICTION_DB": str(db), "DEMO_MODE": "1"}):
        with TestClient(app) as c:
            assert c.post("/simulate", json={"drift": 1.0}).json()["open"] == []
            assert c.post("/simulate", json={"drift": 2.0}).json()["open"]
    assert run(art, db, days=1)["performance"]["live"]["recall_no"] is not None


def test_no_false_alarms_on_imbalanced_data(tmp_path, monkeypatch):
    """The shipped bank model: 12% 'yes', and a balanced model that predicts 'yes' more often than that."""
    from app.main import app
    art = tmp_path / "art"
    subprocess.run([sys.executable, str(ROOT / "train.py"), "--csv", str(ROOT / "datasets/bank.csv"), "--sep", ";",
                    "--drop", "duration", "--out", str(art)], check=True, capture_output=True)
    monkeypatch.setenv("ARTIFACT_DIR", str(art))
    monkeypatch.setenv("PREDICTION_DB", str(tmp_path / "p.db"))
    monkeypatch.setenv("DEMO_MODE", "1")
    with TestClient(app) as c:
        # The friendly form is served, and offers exactly the categories the model was trained on
        page = c.get("/").text
        assert "savings offer" in page and "Classifier Console" in c.get("/console").text
        fields = json.loads(page.split('id="fields">')[1].split("</script>")[0])
        data = pd.read_csv(ROOT / "datasets/bank.csv", sep=";")
        for f in fields:
            if "options" in f and f["name"] != "before":
                assert {v for v, _ in f["options"]} == set(data[f["name"]]), f["name"]
        noisy = sum(bool(c.post("/simulate", json={"drift": 1.0}).json()["open"]) for _ in range(10))
        assert noisy <= 1
        assert c.post("/simulate", json={"drift": 1.5}).json()["open"]


def test_performance_drop_must_exceed_chance():
    from monitoring.monitor import chance_margin
    assert chance_margin(0.63, 35, 104) > 0.2      # few rare-class rows: a wide margin
    assert chance_margin(0.95, 5000, 5000) < 0.05  # plenty of data: the 0.05 limit decides
