import os, shutil
import pytest
from fastapi.testclient import TestClient
from src import core


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ml")
    shutil.copy(core.ROOT / "params.yaml", tmp)
    shutil.copy(core.ROOT / "requirements.txt", tmp)
    core.ROOT, core.RAW = tmp, tmp / "data/raw/churn.csv"
    core.REFERENCE, core.TEST = tmp / "data/processed/ref.csv", tmp / "data/processed/test.csv"
    core.REPORTS = tmp / "reports"
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    os.environ.pop("ADMIN_TOKEN", None)
    os.environ["PREDICTION_LOG"] = str(tmp / "predictions.jsonl")
    from app.main import app
    return TestClient(app)


ROW = {"age": 30, "tenure_months": 3, "monthly_charges": 100, "support_calls": 5}


def test_lifecycle(client):
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=ROW).status_code == 503
    first = client.post("/train", json={}).json()
    assert first["passed"], first["reasons"]
    assert client.post("/promote", json={"version": int(first["version"])}).status_code == 200
    assert client.post("/predict", json=ROW).json()["prediction"] == 1
    assert client.post("/predict", json={**ROW, "age": -1}).status_code == 422
    second = client.post("/train", json={"n_estimators": 100}).json()
    client.post("/promote", json={"version": int(second["version"])})
    assert str(client.post("/rollback").json()["champion"]) == str(first["version"])


def test_gate_blocks_weak_model(client, monkeypatch):
    p = core.params()
    p["gate"]["f1"] = 0.999
    monkeypatch.setattr(core, "params", lambda: p)
    result = core.train()
    assert not result["passed"] and result["version"] is None


def test_drift(client):
    client.post("/simulate", json={"n": 300, "shifted": True})
    result = client.post("/drift").json()
    assert result["columns"]["support_calls"]["drifted"] and result["alert"]
    assert client.get("/performance").json()["labelled"] > 0


def test_admin_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/rollback").status_code == 401


def test_bad_data(client):
    core.RAW.write_text("age,churn\n30,1\n")
    with pytest.raises(ValueError):
        core.preprocess()
