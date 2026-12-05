# The inference engine (Model_Pipeline/serving/, the deployment plan's component A): a private
# Cloud Run service that scores patients' hours with the model the registry marks active. Only the
# Backend's accounts may call it. CI (.github/workflows/engine.yml) builds its image on main and
# rolls it out; Terraform makes the service and leaves its image to CI.

locals {
  watch_bucket  = "${var.project_id}-watch"
  watch_objects = "projects/_/buckets/${local.watch_bucket}/objects"
  model_objects = "projects/_/buckets/${google_storage_bucket.buckets["models"].name}/objects"

  # What the engine reads at start (Model_Pipeline/serving/settings.py).
  engine_env = {
    MODEL_REGISTRY         = "gs://${google_storage_bucket.buckets["models"].name}"
    ENGINE_MODEL_FAMILY    = var.engine_model_family
    ENGINE_HARNET_SOURCE   = "gs://${google_storage_bucket.buckets["training-data"].name}/harnet10"
    ENGINE_CHUNKS          = "gs://${local.watch_bucket}/chunks"
    ENGINE_STORE           = "gs://${local.watch_bucket}/engine-store"
    ENGINE_GRACE_MINUTES   = "15"
    ENGINE_REFRESH_SECONDS = "60"
  }
}

# ---- who it runs as ----------------------------------------------------------------------------

# Reads the registry and harnet10, reads the chunks, keeps its records. No database, no secrets.
resource "google_service_account" "engine" {
  account_id   = "inference-engine"
  display_name = "Inference engine (Cloud Run)"

  depends_on = [google_project_service.apis]
}

# ---- the watch's data ---------------------------------------------------------------------------

# Patients' raw wrist movement, so its own bucket: chunks/ as the phone sent them (the Backend
# writes them on upload), engine-store/ what the engine keeps of each patient-hour. Nothing in it is
# ever public. Deleting a patient's data (the Backend's end-and-purge) removes it at once: no soft
# delete keeps a copy for a week.
resource "google_storage_bucket" "watch" {
  name                        = local.watch_bucket
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  soft_delete_policy {
    retention_duration_seconds = 0
  }

  # The engine's records past a month aren't read again (the patient baseline looks back a week),
  # and any it needs can be rebuilt from the chunks.
  lifecycle_rule {
    condition {
      age            = 30
      matches_prefix = ["engine-store/"]
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.apis]
}

# ---- what the engine may read and write ---------------------------------------------------------

# A list is checked on the bucket, not an object, so each condition's second line lets it list its
# own folder only (as backend.tf's harnet10 grant does).

# The released models of the family it serves: active.json and the versions' bundles. Read only.
resource "google_storage_bucket_iam_member" "engine_registry" {
  bucket = google_storage_bucket.buckets["models"].name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.engine.email}"

  condition {
    title = "served family only"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.model_objects}/${var.engine_model_family}/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("${var.engine_model_family}/")
    EOT
    )
  }
}

# harnet10's weights, and nothing else in the bucket: the licensed data lives there too.
resource "google_storage_bucket_iam_member" "engine_harnet10" {
  bucket = google_storage_bucket.buckets["training-data"].name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.engine.email}"

  condition {
    title = "harnet10-only"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.training_data_objects}/harnet10/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("harnet10/")
    EOT
    )
  }
}

resource "google_storage_bucket_iam_member" "engine_reads_chunks" {
  bucket = google_storage_bucket.watch.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.engine.email}"

  condition {
    title = "chunks only"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.watch_objects}/chunks/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("chunks/")
    EOT
    )
  }
}

# User, not Creator: a record is rewritten when a late chunk arrives for its hour.
resource "google_storage_bucket_iam_member" "engine_store" {
  bucket = google_storage_bucket.watch.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.engine.email}"

  condition {
    title = "its records only"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.watch_objects}/engine-store/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("engine-store/")
    EOT
    )
  }
}

# ---- what the Backend may do with the watch's data ----------------------------------------------

# The API keeps each chunk it accepts (POST /v1/me/watch-chunks). User, not Creator: a resent chunk
# has the same name.
resource "google_storage_bucket_iam_member" "backend_api_chunks" {
  bucket = google_storage_bucket.watch.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.backend_api.email}"

  condition {
    title = "chunks only"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.watch_objects}/chunks/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("chunks/")
    EOT
    )
  }
}

# end-and-purge deletes a patient's chunks and the engine's records of them when monitoring ends.
resource "google_storage_bucket_iam_member" "backend_scoring_purges_watch_data" {
  bucket = google_storage_bucket.watch.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.backend_scoring.email}"

  condition {
    title = "chunks and engine records"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.watch_objects}/chunks/")
      || resource.name.startsWith("${local.watch_objects}/engine-store/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("chunks/")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("engine-store/")
    EOT
    )
  }
}

# ---- the service --------------------------------------------------------------------------------

resource "google_cloud_run_v2_service" "engine" {
  name     = "engine"
  location = var.region
  ingress  = var.engine_ingress

  # Made and changed only by this file; a destroy needs no extra step.
  deletion_protection = false

  # Every request needs run.invoker (engine_invokers, below): Google turns any other away before it
  # reaches the engine, and an unauthenticated one is never billed.
  invoker_iam_disabled = false

  # CI rolls out each image (engine.yml); Terraform makes the service with a placeholder and then
  # leaves the image alone. GCP fills in a service-wide scaling block, as on api and mlflow; the real
  # limits are below.
  lifecycle {
    ignore_changes = [scaling, client, client_version, template[0].containers[0].image]
  }

  template {
    service_account = google_service_account.engine.email
    # Scoring is CPU-bound: a few requests at a time per instance, more instances for more load.
    max_instance_request_concurrency = 4
    timeout                          = "120s"

    scaling {
      # 0 off-hours (it costs nothing idle); 1 for a demo, so no request waits on a cold start.
      min_instance_count = var.engine_min_instances
      max_instance_count = var.engine_max_instances
    }

    containers {
      # Google's sample, only until CI's first roll-out (it listens on $PORT, so the service starts).
      image = "us-docker.pkg.dev/cloudrun/container/hello"

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi" # about 550 MB in use with v1; harnet10 and the kept hours grow with patients
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      # Up to 4 minutes to start: an instance copies harnet10 (120 MB) and the model, checks them and
      # scores its self-test before it listens (serving/app.py's lifespan).
      startup_probe {
        tcp_socket {
          port = 8080
        }
        period_seconds    = 10
        timeout_seconds   = 5
        failure_threshold = 24
      }

      dynamic "env" {
        for_each = local.engine_env
        content {
          name  = env.key
          value = env.value
        }
      }
    }
  }

  depends_on = [google_project_service.apis]
}

# ---- who may call it, and who may roll it out ---------------------------------------------------

# The Backend's API and its scoring jobs, and nothing else.
resource "google_cloud_run_v2_service_iam_member" "engine_invokers" {
  for_each = {
    api     = google_service_account.backend_api.email
    scoring = google_service_account.backend_scoring.email
  }
  name     = google_cloud_run_v2_service.engine.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${each.value}"
}

# CI, as the training account (which signs in from main only, ci_access.tf), rolls out each new
# image: developer on this one service, and use of the engine's account, nothing wider.
resource "google_cloud_run_v2_service_iam_member" "ci_deploys_engine" {
  name     = google_cloud_run_v2_service.engine.name
  location = var.region
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.training.email}"
}

resource "google_service_account_iam_member" "ci_acts_as_engine" {
  service_account_id = google_service_account.engine.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.training.email}"
}

# ---- an alert ------------------------------------------------------------------------------------

resource "google_monitoring_alert_policy" "engine_errors" {
  display_name          = "The inference engine is failing requests"
  combiner              = "OR"
  notification_channels = local.alert_channels

  conditions {
    display_name = "5 or more 5xx answers in 5 minutes"
    condition_threshold {
      filter          = "resource.type=\"cloud_run_revision\" AND resource.label.service_name=\"${google_cloud_run_v2_service.engine.name}\" AND metric.type=\"run.googleapis.com/request_count\" AND metric.label.response_code_class=\"5xx\""
      comparison      = "COMPARISON_GT"
      threshold_value = 4
      duration        = "60s"
      # No 5xx at all sends no data, which closes the alert rather than holding it open.
      evaluation_missing_data = "EVALUATION_MISSING_DATA_INACTIVE"
      aggregations {
        alignment_period     = "300s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }

  alert_strategy {
    notification_prompts = ["OPENED", "CLOSED"]
  }

  documentation {
    subject   = "MedNOVA: the inference engine is failing requests"
    mime_type = "text/markdown"
    content   = <<-EOT
      The engine answered 5 or more requests with a 5xx in 5 minutes: a 503 while it has no model loaded (the registry's active version can't be served), or a 500 for anything else.

      Its logs, in Logs Explorer: `resource.type="cloud_run_revision" resource.labels.service_name="engine" severity>=WARNING`. `GET /v1/model` says which version it serves and its last error.
    EOT
  }
}

output "engine_url" {
  # The Backend's ENGINE_URL. Callers need an ID token for this audience (the URL).
  value = google_cloud_run_v2_service.engine.uri
}
