# Replicating MedNOVA's deployment

This guide stands up your own copy of MedNOVA's deployment in a new Google Cloud project, from a fresh machine. By the end you have:

- the Backend API on Cloud Run;
- the inference engine serving a released model;
- the scheduled jobs (scoring, nightly metrics, drift check, end of monitoring);
- the database, monitoring and email alerts;
- a demo patient whose watch data gets scored and shows in the care portal.

Everything in Google Cloud is Terraform in [`infra/`](infra/). [`infra/bootstrap.sh`](infra/bootstrap.sh) runs it in order and lists what's left to do by hand. This guide covers the script, the steps it can't do for you, and how to check the result.

The team's own deployment is in project `team17-mlops-neu`. Nothing in this guide changes it: every command takes your project.

## 0. Before you start

**Accounts**

- A Google account with billing, and **Owner** on a new project (step 1 makes it).
- A Firebase project for sign-in (step 2): your own, or the team's `mednova-dhruv`, if one of its owners will grant your project access.
- For alert emails, optional: a Gmail account with an app password.

**Tools**

- `gcloud`, `terraform` and `python3`, plus `git`.
- `docker`, running. On an Apple-silicon Mac the images are built for `linux/amd64`, which is slower.
- `gh`, optional.
- `node` 24 to run the care portal (Careportal pins it in `.nvmrc`).

**Code**

The four repos, cloned side by side (`bootstrap.sh` finds the Backend at `../Backend`):

```bash
mkdir mednova && cd mednova
for r in MLModel Backend Careportal AndroidApp; do git clone https://github.com/MLOps-Northeastern-University/$r; done
```

**Licensed inputs**, which are never in Git:

| What | Licence | Needed for |
|---|---|---|
| harnet10's weights ([OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables)) | Academic, non-commercial | The engine and training |
| The COPS dataset ([osf.io/5xvwn](https://osf.io/5xvwn/)) | See its OSF page | Training only |

**Cost.** Cloud SQL runs all the time and is the main cost. Everything else scales to zero when idle. Delete the project when you're done (step 11).

## 1. Your project and settings

```bash
export PROJECT_ID=<your-project-id>          # new, globally unique
export COMPUTE_PROJECT=$PROJECT_ID           # the training VMs run in the same project
export REGION=us-central1

gcloud auth login
gcloud auth application-default login        # the login Terraform uses
gcloud projects create $PROJECT_ID
gcloud billing projects link $PROJECT_ID --billing-account=<billing account id>
gcloud config set project $PROJECT_ID
```

`infra/variables.tf` defaults to the team's values. Override the two that would point at the team's resources:

```bash
export TF_VAR_careportal_origins='["http://localhost:5173"]'   # the portal, run locally in step 7
export TF_VAR_firebase_project=<your Firebase project id>       # leave unset to use mednova-dhruv
```

Keep these variables set in every terminal you use for the steps below.

## 2. Firebase (sign-in and pushes)

Skip this if you use `mednova-dhruv`. Otherwise, in the [Firebase console](https://console.firebase.google.com):

1. **Add a project.** Or add Firebase to an existing Google Cloud project. Its ID is `TF_VAR_firebase_project`.
2. **Authentication → Sign-in method:** turn on **Email/Password**, which staff use, and **Anonymous**, which the patient app uses.
3. **Project settings → Your apps → Add a web app.** Keep its config (`apiKey`, `authDomain`, `projectId`, `appId`). The portal uses all four, and the Backend uses the `apiKey` (step 6).
4. **Optional, for the phone:** also add an Android app, and keep its app ID and sender ID.

## 3. Run bootstrap.sh

From `MLModel/`:

```bash
infra/bootstrap.sh
```

It runs in this order, and skips each part that's already done:

1. **Checks** the tools and your login.
2. **Makes** Terraform's state bucket, `gs://$PROJECT_ID-tfstate`.
3. **Builds and pushes** the Backend's first image and MLflow's image.
4. **Applies** `infra/` and `infra/compute/`, and `infra/` again once the training VM's account exists.
5. **Runs** the `migrate` job, which makes the database tables, and calls the API's `/health`.
6. **Prints** a `TODO` line for each step that's done by hand.

It's safe to run again; the steps below say when to. It stops, without applying anything, if a plan would delete or replace a resource. Read that plan, and set `ALLOW_DESTROY=1` only if the deletion is meant.

The GitHub checks near the end look at the team's repositories, so they show `ok`. In a new project you can ignore them; they matter only for CI (step 10).

## 4. harnet10 and a model to serve

The engine copies harnet10's weights and the active model when it starts. Without them it never becomes ready.

**harnet10's weights**, into `gs://$PROJECT_ID-training-data/harnet10/`. Pick one:

```bash
# A teammate with access to team17-mlops-neu:
gcloud storage cp -r "gs://team17-mlops-neu-training-data/harnet10/*" gs://$PROJECT_ID-training-data/harnet10/

# Anyone else: the official repository, under its licence.
git clone https://github.com/OxWearables/ssl-wearables /tmp/ssl-wearables
gcloud storage cp -r "/tmp/ssl-wearables/*" gs://$PROJECT_ID-training-data/harnet10/
```

Then check that the weights file is where the code looks for it:

```bash
gcloud storage ls gs://$PROJECT_ID-training-data/harnet10/model_check_point/mtl_best.mdl
```

**A released model**, in the registry `gs://$PROJECT_ID-models/parkinsons-risk/`. Copy the team's active release:

```bash
gcloud storage cat gs://team17-mlops-neu-models/parkinsons-risk/active.json    # {"version": N}
N=<that number>
gcloud storage cp -r gs://team17-mlops-neu-models/parkinsons-risk/v$N gs://$PROJECT_ID-models/parkinsons-risk/
printf '{"version": %s}' $N | gcloud storage cp - gs://$PROJECT_ID-models/parkinsons-risk/active.json
```

Without access to the team's bucket, train and release one instead (step 10).

## 5. Roll out the engine, then the current Backend

The team's CI does this on every merge to `main` (`engine.yml` in MLModel, `deploy.yml` in the Backend). In a new project you run it once by hand. **Do the engine first:** the Backend scores only through it.

**The engine.** Terraform made the service with a placeholder image. From `MLModel/`:

```bash
REG=$REGION-docker.pkg.dev/$PROJECT_ID/ml
ENGINE=$REG/engine:$(git rev-parse --short=12 HEAD)
docker build --platform linux/amd64 -f Model_Pipeline/serving/Dockerfile -t $ENGINE .
docker push $ENGINE
gcloud run services update engine --image $ENGINE --region $REGION
```

The rollout waits until the new revision is ready. That takes up to about 4 minutes, while the engine copies harnet10 and the model, checks them and scores a self-test. If it never gets ready, the placeholder keeps serving. Its logs say why, usually harnet10 or `active.json` (step 4).

**The Backend.** `bootstrap.sh` built the API from the commit `infra/backend_run.tf` names, Backend `2e6c76c` from 2026-11-23, which predates the engine. Roll out the current `main` the way `deploy.yml` does. From `Backend/`:

```bash
API=$REG/api:$(git rev-parse --short=7 HEAD)
docker build --platform linux/amd64 -t $API .
docker push $API
gcloud run jobs update migrate --image $API --region $REGION
gcloud run jobs execute migrate --region $REGION --wait
gcloud run services update api --image $API --region $REGION
for job in score-hours model-metrics check-drift end-and-purge; do
  gcloud run jobs update $job --image $API --region $REGION
done
```

## 6. Finish what bootstrap.sh lists

Run `infra/bootstrap.sh --check` to see what's left. It changes nothing. Then:

**The Firebase web API key.** The API needs it to email new staff their password link. Use the `apiKey` from step 2, then run bootstrap again so the API reads it:

```bash
printf %s "<apiKey>" | gcloud secrets versions add backend-firebase-web-api-key --data-file=-
infra/bootstrap.sh
```

**The Backend's roles in the Firebase project.** These are done by hand, because Terraform signs in to your project only. Run them as an owner of the Firebase project:

```bash
FB=${TF_VAR_firebase_project:-mednova-dhruv}; SA=iam.gserviceaccount.com
gcloud projects add-iam-policy-binding $FB --member="serviceAccount:backend-api@$PROJECT_ID.$SA" --role=roles/firebaseauth.admin
gcloud projects add-iam-policy-binding $FB --member="serviceAccount:backend-api@$PROJECT_ID.$SA" --role=roles/firebasecloudmessaging.admin
gcloud projects add-iam-policy-binding $FB --member="serviceAccount:backend-scoring@$PROJECT_ID.$SA" --role=roles/firebasecloudmessaging.admin
```

**Alert emails, optional.** Run bootstrap with the five alert settings. It fills in the `alert-emails` and `alert-smtp` secrets, then applies again so the alerts email those addresses:

```bash
ALERT_EMAIL=<a@x.com,b@y.com> SMTP_HOST=smtp.gmail.com SMTP_PORT=587 \
SMTP_USER=<sender@gmail.com> SMTP_PASSWORD=<app password> infra/bootstrap.sh
```

**The training data and GitHub lines** in the list are for training and CI only (step 10).

## 7. The first admin and the care portal

Staff sign in with an email at the staff domain, `mednova-hospital.org` by default. The first admin is made from a laptop; after that, admins invite staff in the portal.

In `Backend/`, set up Python as its README describes ("Getting started"). Then put these two lines in `.env`:

```bash
FIREBASE_PROJECT_ID=<your Firebase project id>
FIREBASE_WEB_API_KEY=<apiKey>
```

Then:

```bash
python -m scripts.sign_up_test_user admin@mednova-hospital.org <password>
python -m scripts.set_staff_role admin@mednova-hospital.org admin
```

`set_staff_role` signs in to Firebase with your `gcloud auth application-default login`, so your account needs Firebase Authentication Admin in that project. An owner has it.

**The portal.** It runs on your laptop against your API. From `Careportal/`, put these lines in `.env.local`:

```bash
VITE_USE_FAKE_API=false
VITE_API_BASE_URL=<terraform -chdir=../MLModel/infra output -raw BACKEND_API_URL>
VITE_FIREBASE_API_KEY=<apiKey>
VITE_FIREBASE_AUTH_DOMAIN=<authDomain>
VITE_FIREBASE_PROJECT_ID=<projectId>
VITE_FIREBASE_APP_ID=<appId>
```

Then:

```bash
npm ci
npm run dev        # http://localhost:5173: sign in as admin@mednova-hospital.org
```

## 8. A demo patient, scored

1. **In the portal, register a Parkinson's patient** and set the affected side. Scoring skips a patient without one. Keep the one-time enrollment code.
2. **Stream two real COPS hours to the API as that patient's watch.** The script makes the same calls the app makes:

   ```bash
   FIREBASE_WEB_API_KEY=<apiKey> python3 AndroidApp/tools/stream_cops_to_server.py <BACKEND_API_URL> <CODE>
   ```

3. **Wait for the scores.** Each patient is scored at their pace: every 60 minutes by default, or set `TF_VAR_scoring_pace_minutes=5` before bootstrap for a quicker demo. To score the finished hours now, run the backstop by hand:

   ```bash
   gcloud run jobs execute score-hours --region $REGION --wait
   ```

4. **Check the portal.** The patient's day view shows the hours with the model's estimate. An hour that hasn't ended plus 15 minutes is shown as provisional.

## 9. Check it works

| Check | Command or place | Expect |
|---|---|---|
| Nothing left to do | `infra/bootstrap.sh --check` | Only the training and GitHub lines from step 10 |
| The API | `curl "$(terraform -chdir=infra output -raw BACKEND_API_URL)/health"` | `{"status":"ok"}` (not `/healthz`, which Google answers with a 404) |
| The engine | `curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$(terraform -chdir=infra output -raw engine_url)/v1/model"` | The version you copied in step 4 |
| The jobs | Cloud Run → Jobs | `score-hours` hourly at :20; `model-metrics`, `check-drift` and `end-and-purge` nightly at 02:00, 02:30 and 03:00 UTC |
| Monitoring | Monitoring → Dashboards → **MedNOVA Backend** | Requests and job runs, once a day of data is in |
| Scores | The portal, the demo patient's day view | Step 8's hours |

Logs: Logs Explorer, `resource.type="cloud_run_revision" resource.labels.service_name="api"`. For the engine, use `service_name="engine"`. For a job, use `resource.type="cloud_run_job" resource.labels.job_name="score-hours"`.

## 10. Optional: training and CI

The team's workflows sign in to the team's project only. Google Cloud accepts tokens from those repositories' `main` branch and nothing else. To run them against your project, use forks.

1. **Fork MLModel and the Backend.** Point Terraform at the forks. Do this before step 3, or set it later and run bootstrap again:

   ```bash
   export TF_VAR_github_repo=<you>/MLModel TF_VAR_backend_repo=<you>/Backend
   ```

2. **Set the forks' Actions variables** (Settings → Secrets and variables → Actions). `<number>` is your project's number (`gcloud projects describe $PROJECT_ID --format='value(projectNumber)'`):

   | Repo | Variable | Value |
   |---|---|---|
   | MLModel | `GCP_PROJECT_ID`, `GCP_COMPUTE_PROJECT` | `$PROJECT_ID` |
   | MLModel | `GCP_WIF_PROVIDER` | `projects/<number>/locations/global/workloadIdentityPools/github/providers/mlmodel` |
   | MLModel | `GCP_SERVICE_ACCOUNT` | `training@$PROJECT_ID.iam.gserviceaccount.com` |
   | MLModel | `MLFLOW_TRACKING_URI` | `terraform -chdir=infra output -raw MLFLOW_TRACKING_URI` |
   | Backend | `GCP_PROJECT_ID` | `$PROJECT_ID` |
   | Backend | `GCP_WIF_PROVIDER` | `projects/<number>/locations/global/workloadIdentityPools/github/providers/backend` |
   | Backend | `GCP_SERVICE_ACCOUNT` | `backend-deploy@$PROJECT_ID.iam.gserviceaccount.com` |

   Both forks also take the five alert secrets: `ALERT_EMAIL`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER` and `SMTP_PASSWORD`.

3. **Training data.** In the MLModel fork, point DVC at your bucket and commit the change:

   ```bash
   cd Data_Pipeline
   dvc remote modify gcs url gs://$PROJECT_ID-training-data/cops-dvc
   git commit -am "DVC remote: my project"
   ```

   Then fill the remote. A teammate can `dvc pull` from the team's remote first and `dvc push` to yours. Anyone else can build the data with the data pipeline (`Data_Pipeline/README.md`). The full COPS download is 47.9 GB, and `sample` mode takes the 5 smallest participants (1.1 GB).

4. **GPU quota.** New projects have none. Request `GPUS_ALL_REGIONS` of at least 1, and T4 or L4 quota in one of the training regions (`infra/compute/variables.tf`). Or set `compute: cpu` in `Model_Pipeline/config/retrain.yaml`, which is enough for logistic regression.

5. **Train.** In the fork, go to Actions → Model → Run workflow, on `main`. A run that passes every gate releases the next version. `model.yml` then runs `deploy.yml`, which waits until the engine serves it, smoke-tests it through `/v1/score`, and rolls back to the version before if either fails. Actions → Deploy also runs by hand, to deploy or roll back a given version. Merges to `main` then deploy the engine (`engine.yml`) and the Backend (`deploy.yml`) without the manual commands in step 5.

**Optional extras:**

- **Hosting the portal:** follow Careportal's README, "Hosting", in your Firebase project. Then set `TF_VAR_careportal_origins` to the hosted address and run bootstrap again.
- **The phone app:** build it against your API with `./gradlew :app:installDebug -PcareloopApiMode=http -PcareloopApiBaseUrl=<BACKEND_API_URL>`, plus the four `-PcareloopFirebase*` settings from step 2 (AndroidApp README, "Use a real API").
- **A budget alert:** set `TF_VAR_billing_account` and `TF_VAR_budget_alert_email` before step 3.

## 11. Tear down

```bash
gcloud projects delete $PROJECT_ID
```

This removes everything at once. The database has deletion protection, so `terraform destroy` stops at it. A deleted project can be restored for 30 days.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `docker isn't running` | Start Docker, then run bootstrap again |
| `plan deletes or replaces …` | Read the plan (`terraform -chdir=infra plan`). Use `ALLOW_DESTROY=1` only if the deletion is meant |
| The API's revision won't start | A secret it reads has no value. Bootstrap turns those off while they're empty, so run it again rather than `terraform apply` by hand |
| `engine` stays on the placeholder | harnet10 or `active.json` is missing (step 4). See the engine's logs |
| `score-hours` fails with "ENGINE_URL isn't set" | The API and jobs were rolled out before `infra/` was applied. Run bootstrap again, then step 5 |
| `set_staff_role` says the API "requires a quota project" | Run `gcloud auth application-default set-quota-project <Firebase project id>`, then run it again |
| Sign-in fails in the portal | The Firebase settings don't match, or Email/Password is off (step 2). For a hosted portal, also add its address under Authentication → Settings → Authorized domains |
| A patient is never scored | No affected side on their record, or no chunks yet. See `score-hours`' log, which lists the patients it skipped and why |
