# MLOps Dashboard Guide (Person 3)

The Grafana dashboard **"Smart Home Energy Advisor - MLOps Observability"** is the
evaluator's main viewing point. It shows the whole pipeline, left to right:

```
Data  →  Validation  →  Training  →  Registry  →  Deployment  →  Monitoring
```

Open it at **http://localhost:3000** (no login needed; admin/admin to edit).

---

## 1. Layout

| Section | What it shows | Where the data comes from |
|---|---|---|
| **① Pipeline at a glance** (top row) | One tile per stage: dataset hash, validation result, evaluated versions, registered versions, deployed version, monitoring freshness | API `/metrics` |
| **① second row** | API reachable, service ready, running git commit, CI badge, validation report age, validation checks with issues | Prometheus `up`, API `/metrics`, GitHub Actions badge |
| **② Training & registry** | Model comparison table (MAE / RMSE / R² per version), version lineage (run ID, commit, dataset hash, reason for the version), which version is *actually* serving predictions | `reports/model_lifecycle.json`, prediction counters |
| **Quick links** | MLflow, latest Evidently report, all reports, API docs, Prometheus, CI | — |
| **③ Live monitoring** | Drift share, MAE/RMSE, alerts, traffic, latency, output distribution, monitoring failures (the panels that already existed) | monitoring SQLite DB via `/metrics` |

### Colour key (the same on every tile)

| Appearance | Meaning |
|---|---|
| **Green** | Healthy |
| **Yellow** | Warning (e.g. validation passed with anomalies, monitoring a bit late) |
| **Red** | Failed, down, or stale |
| **NO DATA YET** | That stage has not produced anything yet. Nothing is faked as zero. |

Monitoring freshness: green < 2 min since the last cycle, yellow < 10 min, red = monitoring stopped.

---

## 2. New metrics (added to `/metrics`)

| Metric | Meaning |
|---|---|
| `energy_advisor_dataset_version_info{dataset, md5}` | DVC hash of each tracked dataset (from `data/raw/*.dvc`) |
| `energy_advisor_data_validation_status` | 2 = passed, 1 = passed with warnings, 0 = failed (from `reports/data_validation_report.json`) |
| `energy_advisor_data_validation_checks_total` / `_checks_failed` / `_rows` / `_timestamp_seconds` | Validation details |
| `energy_advisor_registered_model_versions` | Number of registry versions |
| `energy_advisor_model_version_info{version, run_id, stage, git_commit, dataset_md5, change}` | Lineage of each version |
| `energy_advisor_model_evaluation{version, metric, eval_dataset}` | Offline MAE / RMSE / R² per version |
| `energy_advisor_deployed_model_info{version, run_id}` | Version selected for deployment |
| `energy_advisor_service_ready`, `energy_advisor_model_loaded` | Same checks as `/ready` |
| `energy_advisor_build_info{git_commit, app_version}` | Code revision of the running API |

All of these are read **at scrape time** from files, so a promotion or rollback shows up
within ~15 seconds without restarting anything. A missing or broken file emits nothing → **NO DATA YET**.

New API endpoints for the Evidently links:
`GET /reports/drift` (list), `GET /reports/drift/latest` (newest HTML report),
`GET /reports/drift/file/<path>` (one report; only `drift_report_*.html` inside `reports/`).

---

## 3. What teammates need to provide

**Person 2 (model versioning)**: after every register / promote / rollback, run:

```bash
python scripts/export_model_lifecycle.py                       # deployed = version with alias "production"
python scripts/export_model_lifecycle.py --deployed-version 1  # explicit choice, e.g. rollback
```

This writes `reports/model_lifecycle.json` from MLflow. To fill every column, log these on
each training run: params `eval_dataset`, `dataset_md5`, and either the MLflow git tag or a
`git_commit` param, plus a model-version **description** explaining why the version exists.
Also make the API label predictions with the real version (e.g. `2`) instead of the class
name. Then the "Version actually serving predictions" tile matches "Deployed model".

If MLflow is not available, the file can be written by hand:

```json
{
  "model_name": "smart-home-energy-advisor",
  "deployed_version": "2",
  "versions": [
    {"version": "1", "run_id": "...", "stage": "archived", "git_commit": "...", "dataset_md5": "...",
     "change": "baseline GBR", "eval_dataset": "validation",
     "metrics": {"MAE": 0.0, "RMSE": 0.0, "R2": 0.0}, "registered_at": "2026-11-20T10:00:00+00:00"}
  ]
}
```

**Person 1 (drift & monitoring)**: nothing new is required. Run monitoring against the same
database the API uses. To get Evidently links working, generate reports (`--reports`) so that
`drift_report_*.html` files land anywhere under `reports/`.

**Person 4 (deployment)**: `docker-compose.yml` now mounts `./reports` and `./data/raw`
read-only into the API, and passes `APP_GIT_COMMIT`. Start the stack with:

```bash
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up -d --build
```

On Render there are no mounts, so the data/validation/registry tiles show **NO DATA YET**
(this is expected and is a documented limitation).

MLflow link: the dashboard points to `http://localhost:5000`. Start it with
`mlflow ui --port 5000` from the folder holding the tracking data.

---

## 4. Demo script (about 3 minutes)

1. **Open the dashboard.** "This is our single view of the whole MLOps pipeline. Each tile is one stage, left to right."
2. **Data.** "Our dataset is versioned with DVC. This is its content hash, so if the data changes, this value changes."
3. **Validation.** "The data passed validation *with warnings*: no critical errors, but anomalies were flagged. The age of the report is shown here."
4. **Training & comparison.** Point to the comparison table: "v1 and v2 were evaluated on the same validation dataset. Lower MAE is better. We chose the deployed version from this evidence."
5. **Registry & lineage.** "Every version links to its MLflow run, the code commit, the dataset hash, and why it was created." Click **MLflow experiments**.
6. **Deployment.** "This is the selected version, and this tile shows which version is actually answering requests. They match."
   - *During Person 2's rollback:* both tiles change to v1 within ~15 seconds.
7. **Service health.** "API is up and ready, this is the running commit, and CI is passing."
8. **Monitoring.** "Monitoring ran seconds ago (green)."
   - *During Person 1's drift demo:* drift share rises, MAE turns yellow/red, an alert appears. Click **Latest Evidently drift report** for the details. After recovery, alerts go back to 0.
9. **Missing data.** "If a stage hasn't produced anything, the tile says NO DATA YET instead of showing a fake zero. If monitoring stops, the freshness tile turns red."

---

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| Data / validation tiles say NO DATA YET in Docker | Check the `./reports` and `./data/raw` mounts: `docker compose exec api ls /app/reports /app/data/raw` |
| Model tiles say NO DATA YET | `reports/model_lifecycle.json` doesn't exist yet. Run `scripts/export_model_lifecycle.py` |
| Monitoring freshness is red | The monitoring process isn't running or is writing to a different database than the API |
| Running code revision = `unknown` | Start compose with `GIT_COMMIT=$(git rev-parse --short HEAD)` |
| CI badge is broken | The browser has no internet access; the link still works when online |
| Evidently link shows "No report yet" | Run a monitoring cycle with report generation enabled |
