# Classifier: from notebook to production

`notebooks/ML.ipynb` compares about 20 classical models on Breast Cancer Wisconsin, or on any CSV such as `bank.csv`, and saves the best pipeline with `joblib`. This repo covers what comes after: **deploy** the model as an API and **monitor** it once it's live.

```
 notebook (explore)  ──►  train.py  ──►  artifacts/  ──►  app/ (FastAPI, Docker)  ──►  users
                                          model.joblib            │  every prediction logged
                                          metadata.json           ▼
                                          reference.csv     data/predictions.db ◄── /feedback (ground truth)
                                                │                 │
                                                └──► monitoring/monitor.py (drift + live accuracy, scheduled)
                                                     Prometheus + Grafana (latency, errors, confidence, real-time)
```

## 1. Train (reproducible)

```bash
pip install -r requirements-dev.txt
python train.py                                        # breast cancer, logistic regression
python train.py --model knn                            # or knn / rf
python train.py --csv bank.csv --sep ";" --target y    # your own data
```

This writes `artifacts/model.joblib` (preprocessing and model as one pipeline, so there is no train/serve skew), `metadata.json` (version, feature schema, offline test metrics) and `reference.csv` (training data used as the drift baseline).

> If you'd rather ship the notebook's own winner, copy its `best_model_pipeline.joblib` to `artifacts/model.joblib`. You still need to run `train.py` once on the same data to produce `metadata.json` and `reference.csv`. Pin the same scikit-learn version as the notebook, because a joblib file only loads reliably with the version that created it.

**What the Docker image ships:** the bank model, predicting whether a customer will accept a term deposit (`datasets/bank.csv`). `duration`, the length of the sales call, is left out because it is only known after the call:

```bash
python train.py --csv datasets/bank.csv --sep ";" --target y --drop duration
```

Test results: it finds 63% of the customers who say yes, and 22% of those it flags really do (12% of all customers say yes). Always answering "no" would score 88% accuracy and find nobody, so judge this model on recall and precision.

## 2. Deploy

**Locally**

```bash
uvicorn app.main:app --port 8000        # interactive docs: http://localhost:8000/docs
```

**Docker, with Prometheus and Grafana**

```bash
docker compose up --build
# API :8000   Prometheus :9090   Grafana :3000 (admin/admin)
```

**Web UI:** http://localhost:8000/ is a plain-language form when the bank model is loaded. The technical console is at http://localhost:8000/console (the same addresses work under Docker):
- **Predict tab:** a form with every model input, a *Fill random example* button, the predicted class with probabilities, and buttons to report the real outcome (this calls `/feedback`).
- **Monitoring tab:** live accuracy vs. offline test, alerts, the predicted-class mix, and per-feature drift (PSI). It uses the same checks as `monitor.py`, over the last 1, 7 or 30 days.

**Call it** (breast cancer model shown; for the bank model use its own fields, listed by `GET /sample`)

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"records":[{"mean radius":14.1,"mean texture":19.3, ... all 30 features ...}]}'
# -> {"results":[{"prediction_id":"…","prediction":"benign","confidence":0.97,"probabilities":{…}}]}

# Later, once the true outcome is known (e.g. biopsy result):
curl -X POST localhost:8000/feedback -H 'content-type: application/json' \
  -d '{"prediction_id":"…","actual":"malignant"}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe for Docker, K8s or a load balancer |
| `GET /model-info` | Live model version and its offline metrics |
| `POST /predict` | Batch scoring (up to 1000 rows). Validates the schema and logs every prediction |
| `POST /feedback` | Attaches ground truth to a past prediction |
| `GET /metrics` | Prometheus metrics |
| `GET /` | Plain-language form for the bank model; other models get the console |
| `GET /console` | Technical UI with raw inputs and monitoring |
| `GET /sample` | Random training row (used by the UI's example button) |
| `GET /monitoring?days=7` | Drift and live-performance report as JSON |
| `GET /alerts` | Open alerts and firing/resolved history |
| `POST /simulate` | Demo traffic. Returns 404 unless `DEMO_MODE=1` |

**Where to host it.** The Docker image runs anywhere containers do: AWS ECS/App Runner, GCP Cloud Run, Azure Container Apps, Kubernetes, Render or Fly.io. For Cloud Run, for example:
`gcloud run deploy classifier --source . --port 8000`.

**Render:** `render.yaml` describes the service. In the Render dashboard choose New > Blueprint, pick this repo and branch, and apply. It turns on `DEMO_MODE` and has no login, so anyone with the URL can use it. Don't rely on the prediction log surviving a restart or redeploy: no disk is attached.

In production, swap SQLite for a managed database (Postgres or BigQuery) so that several replicas can share one prediction log. Run one worker per container, because metrics and the alert loop live in process memory.

## 3. Monitor performance

A deployed model rarely breaks in a loud way. More often the incoming data drifts and accuracy slowly drops. You can watch for this at two levels.

**A. Real-time service health (Prometheus, Grafana)**: `monitoring/alerts.yml`
- p95 latency above 500 ms, error rate above 5%, API down
- **Median prediction confidence below 0.7.** This is an early sign that the model is seeing unfamiliar inputs.
- The predicted-class mix (`prediction_class_total`) is tracked too.

**B. Model quality (scheduled job)**: `monitoring/monitor.py`

```bash
python monitoring/monitor.py --days 7     # exits 1 if any alert fires, so it can page someone
```

| Check | Needs labels? | Alert when |
|---|---|---|
| **Feature drift**: PSI per feature (plus a KS test for numeric features) against `reference.csv` | No (early warning) | PSI > 0.25 |
| **Prediction drift**: share of each predicted class vs. what the model predicted on the test set | No | Shift > 15 points |
| **Live performance**: accuracy, precision, recall and F1 on rows that received `/feedback` | Yes (definitive, but delayed) | Drop > 0.05 vs. offline test metrics, and larger than chance explains |

Run it daily with cron, a Kubernetes CronJob, Airflow or `.github/workflows/monitor.yml`. The full report is written to `reports/monitoring.json`.

**C. Automatic alerts**: `app/alerting.py`

The API runs the section B checks on its latest 300 predictions every minute (once there are at least 200), plus p95 latency and error rate over the last 200 requests. It reports only changes: one message when alerts fire, one when they resolve. Failed deliveries are retried on the next cycle.

```bash
ALERT_WEBHOOK_URL=<your Slack incoming webhook> DEMO_MODE=1 docker compose up --build
```

| Variable | Default | Purpose |
|---|---|---|
| `ALERT_WEBHOOK_URL` | none | Receives `{"text": ...}` (Slack-compatible). Treat it as a secret. Without it, alerts only show in the UI and logs |
| `ALERT_WINDOW_ROWS` | 300 | How many recent predictions to check. Keep it at 200 or more |
| `ALERT_INTERVAL_SECONDS` | 60 | Time between checks |
| `DEMO_MODE` | 0 | `1` adds *Simulate normal traffic* and *Simulate drift* buttons to the Monitoring tab |

This loop can't report that the API itself is down. The `ApiDown` rule in `alerts.yml` detects that, but Prometheus needs an Alertmanager to send it anywhere, and this repo doesn't configure one.

**Try it end to end** (breast cancer model from plain `python train.py`; for the Docker app, use the demo buttons)

```bash
uvicorn app.main:app --port 8000 &
python monitoring/simulate_traffic.py --n 300              # normal traffic
python monitoring/monitor.py --days 1                      # no alerts, live accuracy ≈ 0.97
python monitoring/simulate_traffic.py --n 300 --drift 1.5  # inputs scaled up 50%
python monitoring/monitor.py --days 1                      # PSI alerts, malignant share 37% → 68%,
                                                           # accuracy 0.96 → 0.70, recall 0.94 → 0.51
```

**When alerts fire:** first check the data, because a broken upstream feed or a changed unit is the most common cause. If the drift is real, retrain on recent labelled data with `train.py`, compare the new model against the current one on the same holdout, and deploy the new image. Roll it out gradually (shadow or canary) and keep the old image tag so you can roll back.

> **Medical note:** in this dataset, missing a *malignant* tumour (a false negative) costs far more than a false alarm. When choosing or tuning a model, put recall on the malignant class first and consider lowering its decision threshold. Don't rely on accuracy alone. `recall` in the reports is for *benign*; `recall_malignant` is the one to watch.

## Tests

```bash
pytest -q    # train → serve → predict → feedback → monitor, including a drift-detection check
```
