# MLOps churn pipeline

## Run (Python 3.13)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app --port 8000
Open http://localhost:8000: Train, Promote, Predict, then Send shifted traffic and Check drift.
API docs are at /docs. MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Reproducible pipeline and tests
    git init && dvc init
    dvc repro
    git add . && git commit -m "baseline"
    python -m pytest -q
Remote data storage: `dvc remote add -d store s3://dvc` (for MinIO also set `endpointurl`), then `dvc push`.

## Full stack (Postgres, MinIO, MLflow, API)
Create `.env` with POSTGRES_PASSWORD, MINIO_PASSWORD (8+ characters) and ADMIN_TOKEN, then
`docker compose up --build`. Enter the admin token in the panel.

## Notes
- Data is **synthetic**, so the scores say nothing about real customers. To use real data, replace
  `data/raw/customer_churn.csv` (columns: age, tenure_months, monthly_charges, support_calls, churn).
- Aliases: `candidate` (passed the gate), `champion` (served), `previous` (rollback target).
- Retraining is manual and uses the raw CSV. Logged labels are not merged into it automatically.
- "Send traffic" writes demo rows and labels into the monitoring logs. Delete `data/*.jsonl` before real use.
- `/predict`, `/feedback` and read-only endpoints have no authentication. Ports bind to localhost;
  add TLS and authentication before hosting.
- CI publishes an image to GHCR. Deployment is not included because no host has been chosen.
