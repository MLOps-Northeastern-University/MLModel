# The scoring pace (Backend app/scoring/pace.py): once a minute Cloud Scheduler calls the API's
# POST /internal/scoring/dispatch, which queues a Cloud Task for each patient due; each task calls
# POST /internal/scoring/patients/{id} on the API, which asks the engine (engine.tf) to score them.
# Both calls carry a Google ID token for backend-scheduler made for the API's address, which the API
# checks itself (app/internal_auth.py): the API is public to the internet (backend_run.tf).

locals {
  # The API's own address, for its internal calls' tokens and the tasks' URL. Built, not read from
  # the service (google_cloud_run_v2_service.api.uri), since the service's own settings need it:
  # Cloud Run gives every service https://<name>-<project number>.<region>.run.app.
  api_url = "https://api-${data.google_project.this.number}.${var.region}.run.app"

  # What the API reads for scoring through the engine (Backend app/config.py).
  api_scoring_env = {
    ENGINE_URL           = google_cloud_run_v2_service.engine.uri
    WATCH_CHUNKS         = "gs://${local.watch_bucket}/chunks"
    SCORING_PACE_MINUTES = tostring(var.scoring_pace_minutes)
    SCORING_QUEUE        = google_cloud_tasks_queue.scoring.id
    INTERNAL_URL         = local.api_url
    INTERNAL_CALLER      = google_service_account.backend_scheduler.email
    # So the admin area links each release to its MLflow run (Careportal Monitoring)
    MLFLOW_URL = google_cloud_run_v2_service.mlflow.uri
  }

  # And the jobs: score-hours asks the engine, end-and-purge copies any chunk missing from the
  # bucket and deletes a purged patient's chunks and engine records.
  job_scoring_env = {
    ENGINE_URL   = google_cloud_run_v2_service.engine.uri
    WATCH_CHUNKS = "gs://${local.watch_bucket}/chunks"
    ENGINE_STORE = "gs://${local.watch_bucket}/engine-store"
  }
}

data "google_project" "this" {
  project_id = var.project_id
}

# ---- the queue ----------------------------------------------------------------------------------

resource "google_cloud_tasks_queue" "scoring" {
  name     = "scoring"
  location = var.region

  # At most 4 patients scored at once: the engine takes 4 requests a copy (engine.tf), and the API
  # runs one copy (backend_run.tf).
  rate_limits {
    max_concurrent_dispatches = 4
    max_dispatches_per_second = 5
  }

  # A failed score is tried again for up to 2 minutes, then dropped: by then the patient's next
  # slot, or the hourly score-hours, scores the same hours anyway.
  retry_config {
    max_attempts       = 4
    max_retry_duration = "120s"
    min_backoff        = "5s"
    max_backoff        = "30s"
  }

  depends_on = [google_project_service.apis]
}

# The API queues the tasks...
resource "google_cloud_tasks_queue_iam_member" "api_queues_scoring" {
  name     = google_cloud_tasks_queue.scoring.name
  location = var.region
  role     = "roles/cloudtasks.enqueuer"
  member   = "serviceAccount:${google_service_account.backend_api.email}"
}

# ...each signed as backend-scheduler, which takes using that account.
resource "google_service_account_iam_member" "api_signs_tasks_as_scheduler" {
  service_account_id = google_service_account.backend_scheduler.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.backend_api.email}"
}

# ---- the once-a-minute dispatch ------------------------------------------------------------------

resource "google_cloud_scheduler_job" "scoring_dispatch" {
  name      = "scoring-dispatch"
  region    = var.region
  schedule  = "* * * * *"
  time_zone = "Etc/UTC"
  paused    = var.scoring_paused

  # One try: a missed minute is made up by the next one.
  retry_config {
    retry_count = 0
  }

  http_target {
    http_method = "POST"
    uri         = "${local.api_url}/internal/scoring/dispatch"
    oidc_token {
      service_account_email = google_service_account.backend_scheduler.email
      audience              = local.api_url
    }
  }

  depends_on = [google_project_service.apis]
}
