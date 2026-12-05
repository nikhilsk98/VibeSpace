output "cloud_sql_connection_name" {
  description = "Cloud SQL instance (Cloud SQL Auth Proxy / Cloud Run connection name)"
  value       = google_sql_database_instance.db.connection_name
}

output "staging_url" {
  description = "Staging API"
  value       = google_cloud_run_v2_service.staging.uri
}

output "mlflow_url" {
  description = "MLflow server (private: use gcloud run services proxy vibespace-mlflow --region us-east1 --port 5000)"
  value       = google_cloud_run_v2_service.mlflow.uri
}

output "mlflow_artifact_bucket" {
  description = "MLflow artifact store"
  value       = google_storage_bucket.mlflow_artifacts.url
}

output "secrets" {
  description = "Secret Manager secrets (values are never in the state)"
  value       = { for k, s in google_secret_manager_secret.this : k => s.secret_id }
}

output "redis_endpoint" {
  description = "Upstash Redis endpoint (the full URL with password is only in Secret Manager)"
  value       = upstash_redis_database.redis.endpoint
}

output "firebase_hosting_site" {
  description = "Firebase Hosting site of the React app (Part 5)"
  value       = "https://${google_firebase_hosting_site.app.site_id}.web.app"
}

output "firebase_web_config" {
  description = "Firebase web config for the React app (public values by design; Part 5 / FIREBASE_WEB_API_KEY)"
  value = {
    apiKey     = data.google_firebase_web_app_config.app.api_key
    authDomain = data.google_firebase_web_app_config.app.auth_domain
    projectId  = var.project_id
    appId      = google_firebase_web_app.app.app_id
  }
}

output "token_signer_service_account" {
  description = "Signs Firebase custom tokens for staging smoke and load tests (DEPLOY_TEST_TOKEN_SA)"
  value       = google_service_account.smoke.email
}
