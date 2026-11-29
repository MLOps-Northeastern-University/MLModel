# The settings the other files read. Each has the team's value as its default, so a plain
# `terraform plan` needs no -var flags or .tfvars file.
variable "project_id" {
  # The team project, where everything in this folder is made. The training VMs' project is
  # infra/compute/'s own variable (compute_project), applied separately.
  default = "team17-mlops-neu"
}

variable "region" {
  # One region for everything, where the free tiers are (see the architecture page).
  default = "us-central1"
}

variable "github_repo" {
  # The only repository whose GitHub tokens the mlmodel provider accepts (ci_access.tf), as
  # <org>/<repo>. If the repo is renamed or moved, change this too, or CI can't sign in to GCP.
  default = "MLOps-Northeastern-University/MLModel"
}

variable "backend_repo" {
  # Its deploy workflow logs in as backend-deploy (ci_access.tf).
  default = "MLOps-Northeastern-University/Backend"
}

variable "careportal_origins" {
  # The care portal's addresses: the only web pages that may call the Backend's API from a browser
  # (its CORS_ORIGINS). The portal is hosted on Firebase Hosting (Careportal's README, "Hosting").
  type    = list(string)
  default = ["https://mednova-portal.web.app"]
}

variable "firebase_project" {
  # The Firebase project staff and patients sign in with, and the pushes go through: mednova-dhruv,
  # its own Google Cloud project. Null turns sign-in to the API and pushes to the phone off. The
  # Backend's accounts get their roles there by hand (Backend docs/DEPLOY.md, "Firebase is in its
  # own project"), since Terraform here only signs in to this project.
  type    = string
  default = "mednova-dhruv"
}

variable "firebase_web_api_key_added" {
  # True once backend-firebase-web-api-key (backend.tf) has its value, added by hand:
  #   printf %s "<the web app's key>" | gcloud secrets versions add backend-firebase-web-api-key --data-file=-
  # Only then does the API read it: Cloud Run won't start a service whose secret has no version.
  # Added 2026-11-27, from the hosted portal's Firebase config (mednova-dhruv). bootstrap.sh turns it
  # off while the secret is empty, as in a new project.
  type    = bool
  default = true
}

variable "scoring_paused" {
  # Pauses the scoring: the once-a-minute dispatch (scoring.tf), and score-hours' and check-drift's
  # schedules (backend_run.tf).
  type    = bool
  default = false
}

variable "scoring_pace_minutes" {
  # How often each patient's hours are scored, unless their care plan says otherwise (Live mode is
  # 1): 1, 5, 10, 15, 30 or 60 minutes (Backend app/scoring/pace.py).
  type    = number
  default = 60
  validation {
    condition     = contains([1, 5, 10, 15, 30, 60], var.scoring_pace_minutes)
    error_message = "scoring_pace_minutes divides the hour: 1, 5, 10, 15, 30 or 60."
  }
}

variable "alert_emails_added" {
  # True once alert-emails (monitoring.tf) has the team's addresses, comma-separated, added by hand:
  #   printf %s "<a@x.com,b@y.com>" | gcloud secrets versions add alert-emails --data-file=-
  # Until then the alerts still open, in the console, but email no one. Added 2026-11-25.
  type    = bool
  default = true
}

variable "training_vm_email" {
  # The training VMs' account, made in their own project by compute/ (its output training_vm_email).
  # This project lets it use the buckets, MLflow, the images and its secrets.
  default = "training-vm@finetuning-499422.iam.gserviceaccount.com"
}

variable "engine_model_family" {
  # The registry family the inference engine serves (engine.tf), and the only one it may read.
  default = "parkinsons-risk"
}

variable "engine_ingress" {
  # Where requests to the engine may come from. Every request also needs run.invoker, which only
  # the Backend's accounts have, so a caller outside them is refused either way. INTERNAL_ONLY adds
  # a second wall, once the Backend reaches it through the project's network (Cloud Tasks, or VPC
  # egress from its services): until then it would refuse the Backend too.
  type    = string
  default = "INGRESS_TRAFFIC_ALL"
  validation {
    condition     = contains(["INGRESS_TRAFFIC_ALL", "INGRESS_TRAFFIC_INTERNAL_ONLY"], var.engine_ingress)
    error_message = "engine_ingress is INGRESS_TRAFFIC_ALL or INGRESS_TRAFFIC_INTERNAL_ONLY."
  }
}

variable "engine_min_instances" {
  # 0 costs nothing idle; 1 for a demo day, so no request waits on a cold start (about a dollar a day).
  type    = number
  default = 0
}

variable "engine_max_instances" {
  # A ceiling on cost, even if a bug flooded it.
  type    = number
  default = 3
}

variable "airflow_users" {
  # One Airflow login on the training VM per teammate (secrets.tf makes the passwords).
  default = ["sam", "ayush", "basim", "dhruv", "tejaswini"]
}
