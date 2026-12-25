import hmac, json, logging, os, threading, time, uuid
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src import core

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Churn Prediction API")
PREDICTIONS = Path(os.getenv("PREDICTION_LOG", core.ROOT / "data/predictions.jsonl"))
FEEDBACK = PREDICTIONS.with_name("feedback.jsonl")
lock = threading.Lock()
state = {"model": None, "version": None, "checked": 0.0}


class Customer(BaseModel):
    age: float = Field(ge=18, le=100)
    tenure_months: float = Field(ge=0, le=600)
    monthly_charges: float = Field(ge=0, le=1000)
    support_calls: float = Field(ge=0, le=100)


class Hyper(BaseModel):
    n_estimators: int = Field(200, ge=10, le=500)
    max_depth: int = Field(12, ge=1, le=30)


class Version(BaseModel):
    version: int


class Feedback(BaseModel):
    id: str
    churn: int = Field(ge=0, le=1)


class Simulate(BaseModel):
    n: int = Field(200, ge=30, le=1000)
    shifted: bool = False


def admin(request: Request, x_admin_token: str = Header("")):
    token = os.getenv("ADMIN_TOKEN")
    if token:
        if not hmac.compare_digest(x_admin_token.encode(), token.encode()):
            raise HTTPException(401, "Wrong or missing admin token")
    elif request.client.host not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(403, "Set ADMIN_TOKEN to allow remote admin actions")


def current_model(force=False):
    """Load the approved champion; recheck the alias every 30s."""
    if force or time.time() - state["checked"] > 30:
        v = core.alias_version(core.setup_mlflow(), "champion")
        if v and v.version != state["version"]:
            state.update(model=core.load(v.version), version=v.version)
        state["checked"] = time.time()
    return state["model"], state["version"]


def append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock, path.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def read(path):
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in path.read_text().splitlines()])


def score_and_log(frame):
    model, version = current_model()
    if model is None:
        raise HTTPException(503, "No approved model yet: train one, then promote it")
    prob = model.predict_proba(frame[core.FEATURES])[:, 1]
    rows = [{**f, "id": uuid.uuid4().hex, "ts": time.time(), "version": version,
             "prediction": int(p >= 0.5), "probability": round(float(p), 4)}
            for f, p in zip(frame[core.FEATURES].to_dict("records"), prob)]
    append(PREDICTIONS, rows)
    log.info("predicted rows=%d version=%s first_id=%s", len(rows), version, rows[0]["id"])
    return rows


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if current_model()[0] is None:
        raise HTTPException(503, "no approved model")
    return {"status": "ready", "version": state["version"]}


@app.get("/model")
def model_info():
    return {"name": core.MODEL, "version": current_model()[1]}


@app.post("/predict")
def predict(c: Customer):
    row = score_and_log(pd.DataFrame([c.model_dump()]))[0]
    return {k: row[k] for k in ("id", "prediction", "probability", "version")}


@app.post("/feedback")
def feedback(f: Feedback):
    preds = read(PREDICTIONS)
    if preds.empty or f.id not in set(preds.id):
        raise HTTPException(404, "Unknown prediction id")
    append(FEEDBACK, [f.model_dump()])
    return {"saved": True}


@app.get("/performance")
def performance():
    preds, labels = read(PREDICTIONS), read(FEEDBACK)
    if preds.empty or labels.empty:
        return {"labelled": 0}
    df = preds.merge(labels.drop_duplicates("id", keep="last"), on="id")
    df = df[df.version == current_model()[1]]
    if df.empty:
        return {"labelled": 0}
    tp = int(((df.prediction == 1) & (df.churn == 1)).sum())
    precision = tp / max(int(df.prediction.sum()), 1)
    recall = tp / max(int(df.churn.sum()), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"labelled": len(df), "precision": precision, "recall": recall, "f1": f1,
            "alert": len(df) >= 30 and f1 < core.params()["gate"]["f1"]}


@app.get("/versions")
def versions():
    client = core.setup_mlflow()
    aliases = {a: getattr(core.alias_version(client, a), "version", None)
               for a in ("champion", "candidate", "previous")}
    out = []
    for v in client.search_model_versions(f"name='{core.MODEL}'"):
        run = client.get_run(v.run_id)
        out.append({"version": int(v.version), "f1": run.data.metrics.get("f1"),
                    "recall": run.data.metrics.get("recall"), "params": run.data.params,
                    "aliases": [a for a, n in aliases.items() if str(n) == str(v.version)]})
    return sorted(out, key=lambda x: -x["version"])


@app.post("/train", dependencies=[Depends(admin)])
def train(h: Hyper):
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "Busy, try again")
    try:
        return core.train(h.model_dump())
    finally:
        lock.release()


@app.post("/promote", dependencies=[Depends(admin)])
def promote(v: Version):
    try:
        core.promote(v.version)
    except core.mlflow.exceptions.MlflowException:
        raise HTTPException(404, "Unknown model version")
    return {"champion": current_model(force=True)[1]}


@app.post("/rollback", dependencies=[Depends(admin)])
def rollback():
    try:
        core.rollback()
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"champion": current_model(force=True)[1]}


@app.post("/simulate", dependencies=[Depends(admin)])
def simulate(s: Simulate):
    """Demo traffic sampled from the test set, optionally shifted to cause drift."""
    if not core.TEST.exists():
        core.ingest(); core.preprocess()
    df = pd.read_csv(core.TEST).sample(s.n, replace=True)
    if s.shifted:
        df["monthly_charges"] = (df.monthly_charges * 1.5).clip(upper=1000)
        df["support_calls"] += 3
    rows = score_and_log(df)
    append(FEEDBACK, [{"id": r["id"], "churn": int(y)} for r, y in zip(rows, df[core.TARGET])])
    return {"sent": s.n}


@app.post("/drift", dependencies=[Depends(admin)])
def drift():
    preds = read(PREDICTIONS)
    if len(preds) < 30:
        raise HTTPException(409, "Need at least 30 logged predictions")
    result = core.drift(preds.tail(500))
    if result["alert"]:
        log.warning("DRIFT ALERT share=%.2f", result["share"])
    return result


@app.get("/reports/{name}", dependencies=[Depends(admin)])
def report(name: str):
    path = core.REPORTS / Path(name).name
    if path.suffix != ".html" or not path.is_file():
        raise HTTPException(404, "No such report")
    return FileResponse(path)
