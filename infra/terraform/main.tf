# VibeSpace Phase 4 platform: Cloud SQL (Postgres 15 + pgvector), Upstash Redis, Secret Manager, Firebase
# (Auth + Hosting site), MLflow server and the staging API on Cloud Run, IAM (additive only), DVC bucket versioning.
# Existing resources (production vibespace-api, registries, buckets' contents, existing IAM) are not managed here.
locals {
  labels = {
    app        = "vibespace"
    managed-by = "terraform"
    phase      = "4"
  }
  run_sa    = "vibespace-run@${var.project_id}.iam.gserviceaccount.com"
  ci_sa     = "vibespace-ci@${var.project_id}.iam.gserviceaccount.com"
  images    = "${var.region}-docker.pkg.dev/${var.project_id}/vibespace-images"
  team_user = { for k, v in var.team : k => "user:${v}" }
}
