# System alerts into the care portal's admin area (Careportal Monitoring, Backend app/system_alerts.py).
#
# Every alert policy here (monitoring.tf, engine.tf) notifies a Pub/Sub topic as well as the team's
# emails; the model pipeline publishes its alerts to the same topic (model_pipeline/alerts.py). A push
# subscription hands each message to the API's POST /internal/alerts, with a Google ID token for
# backend-scheduler made for the API's address: the same check as the scoring calls (scoring.tf).
# The emails don't change.

locals {
  # Google's own accounts: Cloud Monitoring publishes the incidents, Pub/Sub signs the pushes.
  monitoring_agent = "service-${data.google_project.this.number}@gcp-sa-monitoring-notification.iam.gserviceaccount.com"
  pubsub_agent     = "service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"

  # Every alert policy notifies these: the emails, and the feed.
  alert_channels = concat(
    google_monitoring_notification_channel.email[*].id,
    [google_monitoring_notification_channel.feed.id],
  )
}

resource "google_pubsub_topic" "ops_alerts" {
  name = "ops-alerts"
  # A message the API couldn't take within a day is dropped: the alert still went by email.
  message_retention_duration = "86400s"

  depends_on = [google_project_service.apis]
}

resource "google_monitoring_notification_channel" "feed" {
  display_name = "Careportal admin area (ops-alerts)"
  type         = "pubsub"
  labels = {
    topic = google_pubsub_topic.ops_alerts.id
  }
}

# Cloud Monitoring makes its account with the first Pub/Sub channel, so the grant waits for it.
resource "google_pubsub_topic_iam_member" "monitoring_publishes" {
  topic  = google_pubsub_topic.ops_alerts.id
  role   = "roles/pubsub.publisher"
  member = "serviceAccount:${local.monitoring_agent}"

  depends_on = [google_monitoring_notification_channel.feed]
}

# The model pipeline's alerts: from CI's account, and from the training VM it runs on.
resource "google_pubsub_topic_iam_member" "training_publishes" {
  for_each = toset(compact([
    "serviceAccount:${google_service_account.training.email}",
    var.training_vm_email == "" ? "" : "serviceAccount:${var.training_vm_email}",
  ]))
  topic  = google_pubsub_topic.ops_alerts.id
  role   = "roles/pubsub.publisher"
  member = each.key
}

# Pub/Sub signs each push as backend-scheduler, the one account the API's internal calls accept.
resource "google_service_account_iam_member" "pubsub_signs_as_scheduler" {
  service_account_id = google_service_account.backend_scheduler.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = "serviceAccount:${local.pubsub_agent}"

  depends_on = [google_pubsub_topic.ops_alerts]
}

resource "google_pubsub_subscription" "ops_alerts_to_api" {
  name  = "ops-alerts-to-api"
  topic = google_pubsub_topic.ops_alerts.id

  push_config {
    push_endpoint = "${local.api_url}/internal/alerts"
    oidc_token {
      service_account_email = google_service_account.backend_scheduler.email
      audience              = local.api_url
    }
  }

  # The API answers 200 even to a message it can't read, so only an API that's down is retried:
  # for up to a day, backing off, then the message is dropped.
  ack_deadline_seconds       = 30
  message_retention_duration = "86400s"
  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "600s"
  }
  expiration_policy {
    ttl = "" # never expires for lack of use
  }

  depends_on = [google_service_account_iam_member.pubsub_signs_as_scheduler]
}

# The topic, for the training VM's settings (airflow/vm/startup.sh) and the model pipeline.
output "OPS_ALERTS_TOPIC" {
  value = google_pubsub_topic.ops_alerts.id
}
