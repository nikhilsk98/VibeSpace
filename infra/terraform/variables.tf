variable "project_id" {
  description = "Google Cloud project"
  type        = string
  default     = "vibespace-mlops"
}

variable "region" {
  description = "Region of every regional resource"
  type        = string
  default     = "us-east1"
}

variable "hosting_site_id" {
  description = "Firebase Hosting site of the React app (contract C5; see README for the name)"
  type        = string
  default     = "vibespace-web" # "vibespace-app" is taken by another Firebase project (global names)
}

variable "google_oauth_client_id" {
  description = "OAuth client of the Google sign-in provider (created in the Firebase console); empty = not managed here"
  type        = string
  default     = ""
}

variable "google_oauth_client_secret" {
  description = "Secret of that OAuth client (TF_VAR_google_oauth_client_secret; never in a file)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "team" {
  description = <<-EOT
    Team Google accounts by role, kept out of the public repository: terraform.tfvars is stored in
    gs://vibespace-tf-state/config/terraform.tfvars (see README). Keys: data (Part 1), model (Part 2),
    platform (Part 4), release (Part 5), owner (project owner, Part 3).
  EOT
  type        = map(string)
}

variable "staging_image" {
  description = "Initial image of vibespace-api-staging; later images are deployed by deploy_staging.sh (ignored here)"
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

variable "mlflow_image_tag" {
  description = "Tag of the MLflow server image in vibespace-images (built by infra/mlflow/build.sh)"
  type        = string
  default     = "3.18.0-7597f61b"
}

variable "upstash_region" {
  description = "Primary region of the Upstash Redis database"
  type        = string
  default     = "us-east-1"
}

variable "db_tier" {
  description = "Cloud SQL tier. db-f1-micro (shared core, about $8/month) bursts and is then capped near 0.2 vCPU, so it serves short peaks only; db-g1-small or db-custom-1-3840 for sustained traffic"
  type        = string
  default     = "db-f1-micro"
}

variable "db_password_version" {
  description = "Increase to rotate both database passwords (and their Secret Manager URLs)"
  type        = number
  default     = 1
}

variable "redis_secret_version" {
  description = "Increase to rewrite vibespace-redis-url (e.g. after rotating the Upstash password)"
  type        = number
  default     = 1
}

variable "staging_env" {
  description = "Extra environment of vibespace-api-staging (feature flags such as RETRIEVER, RANKER)"
  type        = map(string)
  default     = {}
}

variable "app_domains" {
  description = "Hosts that serve the app (FastAPI serves frontend/dist): Firebase Auth authorised domains"
  type        = list(string)
  default = [
    "vibespace-api-218127030715.us-east1.run.app",
    "vibespace-api-jx7ktsdmqa-ue.a.run.app",
    "vibespace-api-staging-218127030715.us-east1.run.app",
    "vibespace-api-staging-jx7ktsdmqa-ue.a.run.app",
  ]
}
