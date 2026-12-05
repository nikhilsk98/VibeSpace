# IAM, additive only: every grant is a *_iam_member (adds one member to one role); no authoritative
# *_iam_policy / *_iam_binding anywhere, so bindings made outside Terraform are never removed.
# Grants that already existed before this code (Phase 4 write roles granted by the owner) are imported and protected
# with prevent_destroy, so Terraform never revokes them.

locals {
  run_member    = "serviceAccount:${local.run_sa}"
  ci_member     = "serviceAccount:${local.ci_sa}"
  mlflow_member = "serviceAccount:${google_service_account.mlflow.email}"

  # Anuj (platform, Part 4): the roles granted by the owner before Phase 4 (imported)
  platform_roles_existing = toset([
    "roles/editor",
    "roles/firebase.admin",
    "roles/resourcemanager.projectIamAdmin",
    "roles/secretmanager.admin",
    "roles/serviceusage.serviceUsageAdmin",
  ])

  # project-level grants created here. platform_sa_admin: lets the platform owner manage service-account-level IAM
  # (the token-signer grants in firebase.tf); release (Nikhil SK): Editor for team resilience + Cloud SQL access.
  project_grants = {
    ci_sql_client      = { role = "roles/cloudsql.client", member = local.ci_member }
    platform_sa_admin  = { role = "roles/iam.serviceAccountAdmin", member = local.team_user["platform"] }
    release_editor     = { role = "roles/editor", member = local.team_user["release"] }
    release_sql_client = { role = "roles/cloudsql.client", member = local.team_user["release"] }
  }

  # who may read each secret (Secret Manager admins, e.g. the platform owner, can already)
  secret_accessors = {
    db_run         = { secret = "db", member = local.run_member }
    db_ci          = { secret = "db", member = local.ci_member }
    db_release     = { secret = "db", member = local.team_user["release"] }
    redis_run      = { secret = "redis", member = local.run_member }
    redis_release  = { secret = "redis", member = local.team_user["release"] }
    mlflow_service = { secret = "mlflow", member = local.mlflow_member }
  }
}

# ---------------------------------------------------------------- runtime, CI and team (project level)
resource "google_project_iam_member" "grants" {
  for_each = local.project_grants
  project  = var.project_id
  role     = each.value.role
  member   = each.value.member
}

# kept separate so the depends_on of the Cloud Run services stay readable
resource "google_project_iam_member" "run_sa" {
  for_each = toset(["roles/cloudsql.client", "roles/cloudtrace.agent"])
  project  = var.project_id
  role     = each.value
  member   = local.run_member
}

resource "google_project_iam_member" "mlflow_sql_client" {
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = local.mlflow_member
}

import {
  for_each = local.platform_roles_existing
  to       = google_project_iam_member.platform_existing[each.value]
  id       = "${var.project_id} ${each.value} ${local.team_user["platform"]}"
}

resource "google_project_iam_member" "platform_existing" {
  for_each = local.platform_roles_existing
  project  = var.project_id
  role     = each.value
  member   = local.team_user["platform"]

  lifecycle {
    prevent_destroy = true
  }
}

# ---------------------------------------------------------------- secrets (per secret)
resource "google_secret_manager_secret_iam_member" "accessors" {
  for_each  = local.secret_accessors
  secret_id = google_secret_manager_secret.this[each.value.secret].id
  role      = "roles/secretmanager.secretAccessor"
  member    = each.value.member
}

# ---------------------------------------------------------------- MLflow artifact bucket
resource "google_storage_bucket_iam_member" "mlflow_artifacts" {
  bucket = google_storage_bucket.mlflow_artifacts.name
  role   = "roles/storage.objectAdmin"
  member = local.mlflow_member
}

# ---------------------------------------------------------------- Phase 4 write roles that already existed (imported)
import {
  to = google_storage_bucket_iam_member.data_dvc_writer
  id = "b/vibespace-dvc-nsk roles/storage.objectUser ${local.team_user["data"]}"
}

resource "google_storage_bucket_iam_member" "data_dvc_writer" {
  bucket = google_storage_bucket.dvc.name
  role   = "roles/storage.objectUser"
  member = local.team_user["data"]

  lifecycle {
    prevent_destroy = true
  }
}

import {
  to = google_storage_bucket_iam_member.model_registry_writer
  id = "b/vibespace-model-registry-nsk roles/storage.objectUser ${local.team_user["model"]}"
}

resource "google_storage_bucket_iam_member" "model_registry_writer" {
  bucket = "vibespace-model-registry-nsk"
  role   = "roles/storage.objectUser"
  member = local.team_user["model"]

  lifecycle {
    prevent_destroy = true
  }
}

import {
  to = google_artifact_registry_repository_iam_member.model_models_writer
  id = "projects/${var.project_id}/locations/${var.region}/repositories/vibespace-models roles/artifactregistry.writer ${local.team_user["model"]}"
}

resource "google_artifact_registry_repository_iam_member" "model_models_writer" {
  project    = var.project_id
  location   = var.region
  repository = "vibespace-models"
  role       = "roles/artifactregistry.writer"
  member     = local.team_user["model"]

  lifecycle {
    prevent_destroy = true
  }
}
