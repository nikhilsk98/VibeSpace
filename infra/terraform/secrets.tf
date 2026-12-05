# Exactly three secrets. Values are written through write-only arguments (not kept in the Terraform state);
# access is granted per secret to the identities that need it (iam.tf).
locals {
  secrets = {
    db     = "vibespace-db-url"
    mlflow = "mlflow-db-url"
    redis  = "vibespace-redis-url"
  }
}

resource "google_secret_manager_secret" "this" {
  for_each  = local.secrets
  secret_id = each.value
  labels    = local.labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

# API (asyncpg) over the Cloud Run Cloud SQL unix socket
resource "google_secret_manager_secret_version" "db" {
  secret                 = google_secret_manager_secret.this["db"].id
  secret_data_wo         = "postgresql+asyncpg://${google_sql_user.app.name}:${ephemeral.random_password.app_db.result}@/${google_sql_database.vibespace.name}?host=/cloudsql/${google_sql_database_instance.db.connection_name}"
  secret_data_wo_version = var.db_password_version
}

# MLflow (SQLAlchemy + psycopg2) over the same socket
resource "google_secret_manager_secret_version" "mlflow" {
  secret                 = google_secret_manager_secret.this["mlflow"].id
  secret_data_wo         = "postgresql://${google_sql_user.mlflow.name}:${ephemeral.random_password.mlflow_db.result}@/${google_sql_database.mlflow.name}?host=/cloudsql/${google_sql_database_instance.db.connection_name}"
  secret_data_wo_version = var.db_password_version
}

resource "google_secret_manager_secret_version" "redis" {
  secret                 = google_secret_manager_secret.this["redis"].id
  secret_data_wo         = "rediss://default:${upstash_redis_database.redis.password}@${upstash_redis_database.redis.endpoint}:${upstash_redis_database.redis.port}"
  secret_data_wo_version = var.redis_secret_version
}
