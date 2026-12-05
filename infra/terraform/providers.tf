# Credentials: Application Default Credentials (gcloud auth application-default login) of a person with the
# Phase 4 platform roles. Firebase and Identity Platform APIs bill quota to the project, hence user_project_override.
# Labels are set per resource (no default_labels), so imported resources such as the DVC bucket keep theirs.
provider "google" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}

provider "google-beta" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}

# UPSTASH_EMAIL and UPSTASH_API_KEY come from the untracked infra/terraform/.env (see README).
provider "upstash" {}
