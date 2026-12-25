"""Data, training, quality gate, registry and drift: the whole model lifecycle."""
import hashlib, json, os, subprocess, sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/customer_churn.csv"
REFERENCE = ROOT / "data/processed/reference.csv"
TEST = ROOT / "data/processed/test.csv"
REPORTS = ROOT / "reports"
FEATURES = ["age", "tenure_months", "monthly_charges", "support_calls"]
TARGET = "churn"
MODEL = "ChurnModel"


def params():
    return yaml.safe_load((ROOT / "params.yaml").read_text())


def setup_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT}/mlflow.db"))
    if not mlflow.get_experiment_by_name("customer-churn"):
        remote = mlflow.get_tracking_uri().startswith("http")
        uri = None if remote else (ROOT / "mlartifacts").as_uri()
        mlflow.create_experiment("customer-churn", artifact_location=uri)
    mlflow.set_experiment("customer-churn")
    return MlflowClient()


def ingest():
    """Create synthetic demo data. Replace RAW with real data using the same columns."""
    if RAW.exists():
        return
    p = params()
    rng = np.random.default_rng(p["seed"])
    n = p["rows"]
    df = pd.DataFrame({
        "age": rng.integers(18, 75, n),
        "tenure_months": rng.integers(0, 72, n),
        "monthly_charges": rng.uniform(20, 120, n).round(2),
        "support_calls": rng.poisson(2, n),
    })
    score = -0.09 * (df.tenure_months - 30) + 0.06 * (df.monthly_charges - 70) + 1.1 * (df.support_calls - 2)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-2 * score))).astype(int)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW, index=False)


def preprocess():
    df = pd.read_csv(RAW)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="raise").drop_duplicates()
    df = df.dropna(subset=[TARGET])
    if not set(df[TARGET]) <= {0, 1}:
        raise ValueError("churn must be 0 or 1")
    df[FEATURES] = df[FEATURES].astype(float)
    train_df, test_df = train_test_split(
        df, test_size=params()["test_size"], random_state=params()["seed"], stratify=df[TARGET])
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(REFERENCE, index=False)
    test_df.to_csv(TEST, index=False)


def score(model, df):
    y, pred = df[TARGET], model.predict(df[FEATURES])
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.getenv("GIT_COMMIT", "unknown")


def alias_version(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL, alias)
    except mlflow.exceptions.MlflowException:
        return None


def load(version):
    return mlflow.sklearn.load_model(f"models:/{MODEL}/{version}")


def train(overrides=None):
    """Train, log to MLflow, apply the gate. Only passing models are registered, as 'candidate'."""
    ingest()
    preprocess()
    p = params()
    hp = {**p["model"], **(overrides or {})}
    client = setup_mlflow()
    tr, te = pd.read_csv(REFERENCE), pd.read_csv(TEST)
    with mlflow.start_run() as run:
        model = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("rf", RandomForestClassifier(random_state=p["seed"], **hp))])
        model.fit(tr[FEATURES], tr[TARGET])
        metrics = score(model, te)
        mlflow.log_params({**hp, "seed": p["seed"]})
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"git_commit": git_commit(),
                         "data_md5": hashlib.md5(RAW.read_bytes()).hexdigest()})
        mlflow.log_artifact(ROOT / "requirements.txt")
        champion = alias_version(client, "champion")
        reasons = [f"{k} {metrics[k]:.3f} < {v}" for k, v in p["gate"].items()
                   if k != "max_regression" and metrics[k] < v]
        if champion:
            old = score(load(champion.version), te)["f1"]
            if metrics["f1"] < old - p["gate"]["max_regression"]:
                reasons.append(f"f1 regresses vs champion ({old:.3f})")
        info = mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle",
            signature=infer_signature(tr[FEATURES], model.predict(tr[FEATURES])))
        version = None
        if not reasons:
            version = mlflow.register_model(info.model_uri, MODEL).version
            client.set_registered_model_alias(MODEL, "candidate", version)
    result = {"run_id": run.info.run_id, "passed": not reasons, "reasons": reasons,
              "version": version, "metrics": metrics}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def promote(version):
    client = setup_mlflow()
    client.get_model_version(MODEL, version)  # only gate-passing models exist in the registry
    current = alias_version(client, "champion")
    if current and str(current.version) != str(version):
        client.set_registered_model_alias(MODEL, "previous", current.version)
    client.set_registered_model_alias(MODEL, "champion", version)


def rollback():
    client = setup_mlflow()
    previous = alias_version(client, "previous")
    if not previous:
        raise ValueError("No previous model to roll back to")
    promote(previous.version)
    return previous.version


def drift(current):
    from evidently import Report
    from evidently.presets import DataDriftPreset
    ref = pd.read_csv(REFERENCE)[FEATURES]
    result = Report([DataDriftPreset()]).run(reference_data=ref, current_data=current[FEATURES])
    REPORTS.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%S%f")
    result.save_html(str(REPORTS / f"drift_{stamp}.html"))
    columns, share = {}, 0.0
    for m in result.dict()["metrics"]:
        cfg, value = m["config"], m["value"]
        if "DriftedColumnsCount" in cfg["type"]:
            share = float(value["share"])
        elif "ValueDrift" in cfg["type"]:
            v, limit = float(value), float(cfg["threshold"])
            # p-value tests drift when below the threshold, distances when above it
            drifted = v < limit if "p_value" in cfg["method"] else v >= limit
            columns[cfg["column"]] = {"score": v, "method": cfg["method"], "drifted": bool(drifted)}
    return {"share": share, "alert": share >= params()["drift_share_alert"],
            "columns": columns, "report": f"drift_{stamp}.html", "rows": len(current)}


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "train"
    if step in ("ingest", "preprocess"):
        {"ingest": ingest, "preprocess": preprocess}[step]()
    else:
        out = train()
        print(json.dumps(out, indent=2))
        sys.exit(0 if out["passed"] else 1)
