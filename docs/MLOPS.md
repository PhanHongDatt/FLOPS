# MLOps operations (ADR-031)

This guide covers experiment tracking and model registry operations. Run-directory CSV files remain the record of results; MLflow is the searchable index. Registry promotion is a separate, explicit action.

## Start MLflow locally

```powershell
docker compose -f docker/docker-compose.yml up -d --build mlflow
Invoke-RestMethod http://localhost:5000/health
```

Open `http://localhost:5000` for the UI. SQLite history is stored in `artifacts/mlruns/` and logged files in `artifacts/mlflow-artifacts/`. Keep both directories to preserve history. A local file URI can be used for tracking without Docker, but model registry operations need a database-backed store such as the Compose SQLite server.

## Track a run

Pass these MLOps options to `scripts/run_fl_experiment.py`:

```powershell
--mlflow-uri http://localhost:5000 --mlflow-experiment FLOPS
```

The run directory remains the source of record. MLflow receives effective parameters, per-round evaluation metrics, per-client fit and communication metrics, and the run artifacts. Use `--mlflow-uri none` to disable tracking. A tracking outage does not stop training unless `--mlflow-required` is supplied. Resuming from the same run directory reopens its saved MLflow run.

For centralized training, `scripts/train_centralized.py` accepts the same URI, experiment, required-tracking, and registration options.

### Kaggle

`http://localhost:5000` refers to the Kaggle notebook itself, not the developer machine. Use a file store inside the notebook session and export its `mlruns` data with the session outputs, or configure a server URI reachable from Kaggle. Do not rely on an unexported session-local store because the Kaggle filesystem is temporary.

## Register, check, promote, and download

Add `--register-model` to an FL or centralized run to package and register it when it finishes. Registration creates a version and moves the `candidate` alias. A downloaded Kaggle run can be backfilled:

```powershell
python scripts/mlops_registry.py register --run-dir <RUN_DIR> --eval-data-yaml <YOLO_ROOT>/data.yaml --weights coco:yolo11m.pt
# Historical Kaggle exports whose run_class disagrees with the completed experiment record:
python scripts/mlops_registry.py register --run-dir <RUN_DIR> --registry-id <EXP-ID>
python scripts/mlops_registry.py list
python scripts/mlops_registry.py check --version 2
python scripts/mlops_registry.py promote --version 2
python scripts/mlops_registry.py download --ref champion --dst artifacts/deploy/champion
```

Promotion policy lives in `configs/mlops/registry.yaml`. By default it accepts only `main` runs, requires matching evaluation protocol, requires higher mAP50, and prohibits drops in target-class AP50. `--force-reason` records an explicit override and the failed checks on the model version. Promotion is not automatic in CI.

For `--registry-id`, the CLI requires a completed entry in `research/experiment_registry/registry.yaml` and an exact run-name/ID/status/seed/partition match in `artifacts/results/summary/runs_summary.csv`. The model card and version tags retain both the registry classification and original exported classification for audit.

The package contains `final_params.npz` and `model_meta.json`. Reconstruct it with `load_packaged_model` in a compatible environment that has Ultralytics installed.

## CI and verification

GitHub Actions runs critical-error lint, non-slow tests, and builds and health-checks the MLflow image. MLOps tests exercise tracking/resume and registry registration/promotion against temporary SQLite stores; they do not need Docker.

```powershell
python -m pytest tests/test_mlops_tracking.py tests/test_mlops_fit_tracking.py tests/test_mlops_registry.py -q
```

The local MLflow service can be checked separately:

```powershell
docker compose -f docker/docker-compose.yml ps mlflow
Invoke-RestMethod http://localhost:5000/health
```
