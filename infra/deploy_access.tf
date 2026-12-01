# What the deploy workflow (.github/workflows/deploy.yml, Model_Pipeline/model_pipeline/deploy.py)
# needs beyond what the training account has: it signs in as training (from main only,
# ci_access.tf), already writes the registry (training_buckets), and now also calls the engine and
# writes the smoke test's chunks. Nothing else: no database, no patients' chunks.

# GET /v1/model and POST /v1/score, as the Backend calls them, to check a release before and after
# it goes live. run.invoker on this one service only, beside the Backend's two (engine.tf).
resource "google_cloud_run_v2_service_iam_member" "deploy_calls_engine" {
  name     = google_cloud_run_v2_service.engine.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.training.email}"
}

# The smoke test's made-up hour goes where the Backend puts a patient's chunks, under the patient
# id deploy-smoke, so the engine reads it exactly as it reads theirs; deploy.py deletes it after.
# User, not Creator: the same hour's chunks are written again when two checks run within an hour.
# Only that one folder: the training account never sees a patient's movement data. No slash after
# the name, so a look-up of the bare folder (gcsfs's exists and rm make one) is allowed too, as the
# engine's grants note. This assumes no Backend patient id starts with deploy-smoke (P1 to confirm).
resource "google_storage_bucket_iam_member" "deploy_smoke_chunks" {
  bucket = google_storage_bucket.watch.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.training.email}"

  condition {
    title = "smoke-test chunks only"
    expression = trimspace(<<-EOT
      resource.name.startsWith("${local.watch_objects}/chunks/deploy-smoke")
      || api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("chunks/deploy-smoke")
    EOT
    )
  }
}
