# MLModel

The data and model pipelines for our Parkinson's monitoring system, and the inference engine that serves the model. From the watch's wrist movement, the doses and the check-ins, the model estimates each hour whether the patient is asleep, their waking state (OFF, ON or dyskinetic, the diary's kinesia score) and their tremor, now and in the next hour, with a score for every 10-second window. The [Backend](https://github.com/MLOps-Northeastern-University/Backend) has the engine score each patient's hours and serves them to the care portal.

> **Status:** built and deployed in the team's GCP project. The data pipeline, the model pipeline with its gates and registry, the inference engine on Cloud Run, CI/CD that trains on a GPU VM and deploys or rolls back a release, Cloud Monitoring alerts, and retraining on drift. All of it is Terraform in [infra/](infra/); [REPLICATION.md](REPLICATION.md) stands it up in a new project.

## What this repo does

| Part | Status | What it does |
|---|---|---|
| **Data pipeline** | Done: [Data_Pipeline/README.md](Data_Pipeline/README.md) | Downloads the COPS dataset and builds the model's inputs: 10-second wrist windows at 30 Hz, every diary hour with its answers, every dose with its LEDD, and one row per patient. Checks them against the model's data contract, reports label balance per group, and versions the output with DVC. It runs as an Airflow DAG or as one command. |
| **Model pipeline** | Done: [Model_Pipeline/README.md](Model_Pipeline/README.md) | Tunes and trains three model families (logistic regression, boosting, a causal transformer on harnet10's features) with patient-grouped splits, picks one by the rank score, and checks it through the leakage, validation, bias and release gates before it goes into the model registry. Every run is logged to the hosted MLflow. It runs as an Airflow DAG on a GPU VM that CI makes for the run. |
| **Inference engine** | Done: [Model_Pipeline/serving/](Model_Pipeline/serving/) | A private Cloud Run service (FastAPI) that scores a patient's hours with whatever version the registry marks active, and picks up a release or a rollback within a minute with no redeploy. Only the Backend calls it. |
| **Release and rollback** | Done: [Model_Pipeline/README.md, "Deploying a release"](Model_Pipeline/README.md#deploying-a-release) | A new model is released only if its rank score beats the active model's. `deploy.yml` then checks that the engine serves it and passes a smoke test, and rolls back to the version before if either fails. Rollback by hand is one workflow run. |
| **Monitoring and retraining** | Done | Cloud Monitoring alerts email the team and reach the care portal's admin area (`infra/monitoring.tf`, `infra/alerts_feed.tf`). Each night the Backend checks drift on the model's P(OFF), P(dyskinetic) and P(any tremor); `drift.yml` turns a report into a GitHub issue that becomes a retrain if nobody closes it within 24 hours. |

## Dataset

| Dataset | Use | Access |
|---|---|---|
| COPS ([osf.io/5xvwn](https://osf.io/5xvwn/)) | People with Parkinson's at home: both wrists at 100 Hz, an hourly symptom diary (the label: off, on, or dyskinetic), MDS-UPDRS III exams, and demographics. 66 participants, 47.9 GB. | Public download from OSF. The pipeline downloads it. |

The dataset itself is **not** stored in this repo. DVC versions the pipeline's outputs.

## Related repos

| Repo | Role |
|---|---|
| [AndroidApp](https://github.com/MLOps-Northeastern-University/AndroidApp) | Patient app (native Android, Java), collects watch data |
| [Backend](https://github.com/MLOps-Northeastern-University/Backend) | Serves this repo's model |
| [Careportal](https://github.com/MLOps-Northeastern-University/Careportal) | Clinician web portal |
| **MLModel** | This repo |

## Architecture

The options we considered for each technical choice and why we picked the one we did: [ARCHITECTURE.md](ARCHITECTURE.md).

What the model has to produce for the dashboard, the data and inputs it can use, and the decisions made about it: [MODEL.md](MODEL.md).

## Tools

| Job | Tool |
|---|---|
| Orchestration | Airflow 2.10 in Docker, one Airflow for both DAGs ([airflow/](airflow/README.md)) |
| Data versioning | DVC (`Data_Pipeline/dvc.yaml`, `dvc.lock`), remote in GCS |
| Data checks and anomalies | Our own checks with pandas against the model's data contract (`Data_Pipeline/data_pipeline/checks.py`) |
| Models and tuning | PyTorch, scikit-learn, Optuna |
| Experiment tracking | MLflow, hosted on Cloud Run with Cloud SQL and GCS behind it |
| Bias slicing | Fairlearn |
| Serving | FastAPI on Cloud Run (`Model_Pipeline/serving/`) |
| Infrastructure | Terraform (`infra/`), GitHub Actions with Workload Identity Federation (no key files) |
| Tests and style | pytest (coverage floor 85% for the data pipeline, 90% for the model pipeline and engine), flake8 |

## Getting started

Only Docker is needed. From `Data_Pipeline/`:

```bash
docker compose run --rm tests       # the tests (the first run builds the image)
docker compose run --rm pipeline    # the pipeline on 5 participants, 1.08 GB download
```

To run it without Docker, on Python 3.12, see the [quick start in Data_Pipeline/README.md](Data_Pipeline/README.md#quick-start-only-docker-needed). Both pipelines also run as DAGs on one Airflow, in [airflow/](airflow/README.md).

To stand up the whole deployment in your own Google Cloud project (the Backend, the engine, the scheduled jobs and monitoring), follow [REPLICATION.md](REPLICATION.md).

## Running tests

From `Data_Pipeline/` or `Model_Pipeline/`: `docker compose run --rm tests`, or `pytest -v` with Python 3.12. The DAGs' tests run in the Airflow image: `docker compose run --rm tests` in `airflow/`. The tests use small synthetic files, so they download nothing.

## Data rules

- **Never commit data, extracted features or model weights.** Git holds code only. DVC versions the data. Only the summary reports with no participant IDs are in Git.
- Cite the COPS dataset as its OSF page requires.

## Checks

Every PR and every push to `dev` or `main` runs [.github/workflows/checks.yml](.github/workflows/checks.yml). Once branch protection requires them, a PR can't merge until they pass.

| Check | What it does |
|---|---|
| Secret scan | Fails if a key, token or password is committed (gitleaks) |
| Data file guard | Fails on data or model files (`.csv`, `.h5`, `.pt` and similar) or any file over 5 MB. Small synthetic test data may go in `tests/fixtures/`. |
| Markdown lint | Fails on broken Markdown. Rules are relaxed; see `.markdownlint-cli2.yaml`. |
| Data pipeline tests | flake8, pytest with an 85% coverage floor, and `dvc dag`, on Python 3.12 |
| Model pipeline tests | flake8, a check that `retrain.yaml` is valid, and pytest over the model pipeline and the engine with a 90% coverage floor, on Python 3.12 |
| Airflow DAGs | both DAGs load, connect in order and run each step in its pipeline's image, in the Airflow image |

The other workflows run the deployment:

| Workflow | When | What it does |
|---|---|---|
| [model.yml](.github/workflows/model.yml) | A merge into `main` that bumps `Model_Pipeline/config/retrain.yaml`'s `request`, by hand, or a drift retrain | Trains on a VM made for the run (an L4 or T4 GPU machine, or a CPU one, in the first zone GCP has free): the model DAG in Airflow, logged to the hosted MLflow. Emails the team the result, and after a release runs `deploy.yml`'s `verify` |
| [deploy.yml](.github/workflows/deploy.yml) | After a release, or by hand | Makes a version active, checks the engine serves it and passes a smoke test, and rolls back if not; `rollback` by hand |
| [engine.yml](.github/workflows/engine.yml) | A push to `main` that changes the engine's code | Builds the engine's image and rolls it out to Cloud Run; the old revision keeps serving if the new one fails its startup probe |
| [drift.yml](.github/workflows/drift.yml) | Hourly | Turns the Backend's drift report into a GitHub issue, and starts a retrain when an issue is still open after 24 hours |
| [data-version.yml](.github/workflows/data-version.yml) | Hourly | Opens the PR with the new `dvc.lock` for a data run that changed the data |

How they work, their settings, and how they map to the assignment's CI/CD section: [Model_Pipeline/README.md, "Running in the cloud"](Model_Pipeline/README.md#running-in-the-cloud).

Dependabot opens PRs to keep the workflow's actions up to date.

To run the Markdown check locally: `npx markdownlint-cli2 "**/*.md"`

## Contributing

`main` holds the stable version we demo and submit. `dev` is where work comes together. Nobody pushes directly to either.

1. Branch from `dev` as `<your-name>/<issue>-short-name`, e.g. `sam/7-pads-loader`.
2. Add a row to **Progress** below in the same PR.
3. Open a PR into `dev`. CI must pass and one teammate must approve.
4. Squash-merge into `dev` and delete the branch.

**Releases:** when `dev` is stable (end of a sprint, or before a graded submission), open a PR from `dev` into `main`. Merge it with **Create a merge commit**, not squash. Squashing here makes the two branches' histories diverge and causes false conflicts on every later release.

## Progress

Newest first. One row per milestone, not per small change.

| Date | Who | What changed | PR |
|---|---|---|---|
| 2026-12-06 | Shaikh Basim | READMEs brought up to date: this one's status, parts, tools, checks and workflows; the model pipeline's bias and release gates, drift on three outputs, the release-with-a-drop alert and MLflow's upload limit | (this PR) |
| 2026-12-05 | Sam Selvaraj | The gates use the rank score's parts. Bias judges each patient's own OFF, dyskinetic and tremor AUC, balanced accuracy and sleep, averaged per group, only on the columns that describe the person (`bias.judge_columns`; visit is reported, not judged): a gap fails when it's over 0.10 and beats 2,000 shuffles of the patients among the groups (p < 0.05). The release gate blocks on the rank score alone; a part or sleep that falls more than 0.05 against the active model is emailed and tagged `release_gate_drops`, so the team can roll back. Retrain request 4 | #71 |
| 2026-12-04 | Shaikh Basim | Alerts: every Cloud Monitoring policy tells its channels when an incident closes as well as when it opens, so the care portal's admin area closes the alert too (it stayed open before). The team's emails get the close as well | — |
| 2026-12-04 | Sam Selvaraj | MLflow uploads leave out a file over 30 MB (Cloud Run refuses a request over 32 MiB with a 413) and name it in the run's `skipped_artifacts` tag; the file stays in the run's outputs, which export reads. OpenTelemetry pinned at 1.45.3. Retrain request 3 | #68 |
| 2026-12-04 | Sam Selvaraj | One rank score picks and tunes every model and the transformer's epoch: the per-patient AUC for OFF, dyskinetic and tremor plus balanced accuracy, each measured above chance; the leakage check covers every candidate and the transformer picks its epoch on held-back training patients. The waking state as 3 classes (OFF, ON, dyskinetic), and the engine's P(dyskinetic) and tremor for each window and hour. The engine serves the transformer: the patient's doses as LEDD (the bundle's `ledd.yaml`; an unknown drug is skipped with a warning and scoring goes on), check-ins, and DBS (not set scores as no). Boosting's and logistic's tremor read the raw features; the export ships prediction references, so drift is checked on each output. Released in #64 | (this PR) |
| 2026-12-01 | Ayush Varma | Deployment (P4, components F and G): `deploy.yml` and `model_pipeline/deploy.py` put a released version live on the engine and check it (served on 3 checks in a row, then a smoke test through `/v1/score` on a made-up hour of watch chunks), rolling back to the version before when either fails; `model.yml` runs it after every release, and it runs by hand to deploy or roll back a version. Each attempt is a deploy record in the registry's `deploys/`. Export adds `reference.json` (a made-up input and the model's outputs on it), which the engine now checks at load. `infra/deploy_access.tf`: the training account may call the engine and write `chunks/deploy-smoke/` only | (this PR) |
| 2026-12-01 | Sam Selvaraj | System alerts into the care portal's admin area (`infra/alerts_feed.tf`): every alert policy also notifies an `ops-alerts` Pub/Sub topic, which a push subscription hands to the Backend's `/internal/alerts` signed as backend-scheduler; the model pipeline's alerts publish there too (`alerts.send_feed`, `OPS_ALERTS_TOPIC` on the training VM). The API gets `MLFLOW_URL`, so each release links to its run. The emails don't change | — |
| 2026-11-29 | Sam Selvaraj | The engine returns each scored hour's worn 10-s windows too (start, P(OFF) if awake, P(asleep)), for a model that scores windows, so the care portal's timeline can be zoomed in from hours to single windows. The hour's own scores are unchanged: their averages | — |
| 2026-11-29 | Shaikh Basim | `infra/bootstrap.sh` in a new project: it builds MLflow's image too, leaves the Firebase web key off while its secret is empty, and checks the DVC remote and its data. `imports.tf` removed (it named the team's buckets), and MLflow writes to this project's models bucket (`ARTIFACTS_DESTINATION` in `mlflow.tf`) | — |
| 2026-11-29 | Sam Selvaraj | The Backend scores through the engine at each patient's pace (`infra/scoring.tf`): the Cloud Tasks queue `scoring`, the once-a-minute `scoring-dispatch` schedule with an ID token for `backend-scheduler`, and the API's and jobs' engine, watch bucket and pace settings. `score-hours` becomes a small backstop, and `backend-scoring` no longer reads harnet10 | — |
| 2026-11-28 | Sam Selvaraj | The inference engine (`Model_Pipeline/serving/`, the deployment plan's component A): a private Cloud Run service that scores a patient's hours with whatever version the registry marks active, of any family, swapping in a release or a rollback within a minute with no redeploy, after checking its SHA-256, harnet10's weights and a self-test. It cuts windows from the watch's chunks with the data pipeline's own code, keeps each patient-hour's record so an hour is featurised once, and scores the current hour so far (marked not final), so the scoring pace can be anything from a minute to an hour. The patient baseline takes kept per-hour sums (`patient_baseline.HourSums`), which score exactly as the windows would. Its image, `engine.yml` (built and rolled out on main), and `infra/engine.tf` (the service, a bucket for the watch's data, access for the Backend only, an alert). Not called by the Backend yet | (this PR) |
| 2026-11-25 | Shaikh Basim | `infra/bootstrap.sh`: sets up the deployment in a Google Cloud project, or with `--check` changes nothing and shows both Terraform plans, `/health`, and each step done by hand as `ok` or `TODO`. It makes the state bucket and the Backend's first image, applies `infra/` and `infra/compute/` (the training VM's grants once its account exists), fills the alert secrets, and runs `migrate`. It stops on any plan that deletes or replaces something | (this PR) |
| 2026-11-25 | Shaikh Basim | Two more team emails: "Retrain started" from `model.yml` as soon as a model run is decided (why, who started it, the run's link; "(drift)" for a drift retrain), and "Rolled back" from `register.py`'s `rollback()`, with the version it went back to. The registry's Images row in `Model_Pipeline/README.md` corrected | (this PR) |
| 2026-11-25 | Shaikh Basim | Monitoring for the deployed Backend (`monitoring.tf`, applied): an uptime check on the API's `/health` every 15 minutes, and alerts that email the team when the API is down, answers 5 or more 5xx in 5 minutes, a job fails (after its retry), or `score-hours` hasn't succeeded for 3 hours. Only failures email, never a success or a cleared alert. The addresses are in Secret Manager (`alert-emails`), not the repo. A dashboard, "MedNOVA Backend": requests, latency, 5xx, instances and job runs | (this PR) |
| 2026-11-24 | Shaikh Basim | The Backend's jobs on Cloud Run and their schedules (`backend_run.tf`, applied): `migrate`, which the deploy runs before each new version, then `score-hours` hourly and `model-metrics`, `check-drift` and `end-and-purge` nightly, all from the API's image as `backend-scoring`. Cloud Scheduler starts them as `backend-scheduler`, which may only start them. `migrate` has made the tables. `score-hours` and `check-drift` stay paused (`scoring_paused`) until harnet10's weights are in `training-data/harnet10/` | (this PR) |
| 2026-11-23 | Shaikh Basim | The Backend's API on Cloud Run (`backend_run.tf`, applied): the `api` service as `backend-api`, with the database connection, its two secrets, public access (the API checks Firebase sign-ins itself), one instance at most for `mednova-db`'s connections, and the image left to the Backend's deploy workflow. `careportal_origins` and `firebase_project` wait on the portal's address and the Firebase project. Comments through the pipelines, CI and `infra/` on why things are as they are | (this PR) |
| 2026-11-23 | Shaikh Basim | The Backend's deploys sign in to Google Cloud without a key (`ci_access.tf`, applied): a `backend` provider in the `github` pool that trusts only the Backend repository, and the `backend-deploy` account its deploy workflow runs as, which may push to `ml`, update Cloud Run, and run it as `backend-api` or `backend-scoring` only. Tested from the Backend repo | (this PR) |
| 2026-11-22 | Shaikh Basim | The Backend's deploy, first part, as Terraform in `infra/` (applied): the Cloud Scheduler, Logging and Monitoring APIs; the Backend's database and user on `mednova-db`, with `DATABASE_URL` and `SECRET_KEY` in Secret Manager (`backend.tf`); and the two accounts it runs as, `backend-api` for the public API and `backend-scoring` for the scoring jobs, each with only what it uses (the jobs reach `harnet10/` and `drift/` in the training-data bucket, not the licensed data) | (this PR) |
| 2026-11-18 | Sam Selvaraj | Training as a production loop: one Airflow for both pipelines (`airflow/`), each step in its pipeline's image, on a training VM CI makes per run (a T4, else an L4, or an e2 for CPU, in the first zone GCP has free) and that deletes itself; `retrain.yaml` decides what trains on a merge; `--candidates` and `--tune`; every model step runnable on its own; CI opens a PR for each new data version, and turns the Backend's drift reports into issues that retrain if left open 24 h. Terraform for the VMs (`infra/compute/`) and their access. The packages renamed `data_pipeline` and `model_pipeline`, Python 3.12, and sample mode no longer downloads every participant | (this PR) |
| 2026-11-15 | Sam Selvaraj | First full run on real data: the 66-patient split (10 test, 6 demo, 50 development), the data pipeline through Airflow on 60 participants with the data and split under DVC, then tuning and the whole model pipeline on a GCP GPU machine, logged to the hosted MLflow. Model pipeline (P2): each patient compared with their own past week (within-patient OFF from chance to about 0.64), early stopping by OFF, charts per run, and leakage and bias gates that judge what they should. Docs updated with the results and what was tested | #22 |
| 2026-11-15 | Ayush Varma | Model pipeline (P4): the registry in the models bucket (`MODEL_REGISTRY` in CI), a `status` and `rollback` command, and the release gate skips a metric neither model has | (this PR) |
| 2026-11-15 | Ayush Varma | Model pipeline (P4): export for the server (the saved model folder, manifest, metrics, stats and bias report; harnet10 not bundled), optional device export off by default, and select no longer needs `exportable` | (this PR) |
| 2026-11-14 | Tejaswini Sarikonda | Model pipeline (P3): the bias step (slices scored with Fairlearn, the bias gate with an alert, mitigation by reweighing as a new `_reweighted` candidate, `bias.json`, `bias_report.md` and plots) and the explain step (exact Shapley values over each model's input groups, the AUC drop when a group is left out, plots). Tested on synthetic data | (this PR) |
| 2026-11-14 | Dhruv Puri | Model pipeline (P1): evaluate and the validation gate, after train: a 95% interval for each pooled AUC from resampling patients, AUCs per fold and per patient, ROC plots and each candidate's `metrics.json`, with `gates_passed` set for select. Model pipeline reads the rebuilt data pipeline's output (`hours.csv`, `windows/manifest.json`) | (this PR) |
| 2026-11-14 | Dhruv Puri | Data pipeline rebuilt for the window model: 10-s 30 Hz windows from the more affected wrist with an orientation fix, every diary hour kept, dose events and a patients table, 18 modules down to 8. Run on the model team's 10 participants and pushed as a DVC data version | (this PR) |
| 2026-11-14 | Shaikh Basim | Model pipeline (P5): the GCP project as Terraform in `infra/` (buckets, Workload Identity Federation for CI, Artifact Registry, Cloud SQL, the hosted MLflow on Cloud Run), the run command through every step (train, evaluate, bias, explain, select, release gate, export, register), the `model.yml` CI workflow, email alerts, and the shared DVC remote | (this PR) |
| 2026-11-13 | Ayush Varma | Model pipeline (P4): model selection, the release gate against production, the export bundle, and the registry with rollback. Placeholders for the phone runtime, the registry location and the Backend endpoint | (this PR) |
| 2026-11-11 | Sam Selvaraj | Model: the design decisions in MODEL.md. Model pipeline core: targets (kinesia score and tremor, now and next hour), the Dataset contract with a versioned window spec, the tracker contract with in-memory and MLflow trackers, and production logging. Data pipeline: dose events with LEDD from Jost et al. 2023. Fixed the Dependabot alerts | (this PR) |
| 2026-10-25 | Ayush Varma | Data pipeline run on 5 sample participants with `dvc repro` and Airflow, first DVC data version, results, bias findings, Gantt chart and screenshots in the docs, and this README updated | (this PR) |
| 2026-10-24 | Sam Selvaraj | Data pipeline: DVC, 7× faster processing, robustness fixes, CI, and tests (coverage 92%) | #5 |
| 2026-10-22 | Shaikh Basim | Data pipeline: fixed the run and the Airflow setup | #4 |
| 2026-10-21 | Tejaswini Sarikonda | Data pipeline: download, features, cleaning, validation, anomalies, bias, DAG, DVC stage, Docker and tests | #3 |
| 2026-10-12 | Sam Selvaraj | Repo setup: README, ARCHITECTURE.md, CI checks (secret scan, data file guard, Markdown lint) and the `dev` branch flow | — |
