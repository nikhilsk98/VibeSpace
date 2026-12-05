# Cloud SQL Postgres 15 (pgvector is enabled by the first Alembic migration: CREATE EXTENSION vector).
# Smallest shared-core tier by default (var.db_tier); automated daily backups (7 kept); point-in-time recovery off (cost); deletion protection
# on. Public IP with NO authorised networks and encrypted connections only: the only way in is an IAM-authorised
# Cloud SQL connector (Cloud Run's built-in connector, or the Cloud SQL Auth Proxy for migrations).
resource "google_sql_database_instance" "db" {
  name                = "vibespace-db"
  database_version    = "POSTGRES_15"
  region              = var.region
  deletion_protection = true

  settings {
    tier                        = var.db_tier
    edition                     = "ENTERPRISE"
    availability_type           = "ZONAL"
    disk_type                   = "PD_SSD"
    disk_size                   = 10
    disk_autoresize             = true
    disk_autoresize_limit       = 20
    deletion_protection_enabled = true
    user_labels                 = local.labels

    backup_configuration {
      enabled                        = true
      start_time                     = "07:00"
      point_in_time_recovery_enabled = false
      backup_retention_settings {
        retained_backups = 7
      }
    }

    ip_configuration {
      ipv4_enabled = true
      ssl_mode     = "ENCRYPTED_ONLY"
    }

    maintenance_window {
      day          = 7
      hour         = 8
      update_track = "stable"
    }

    insights_config {
      query_insights_enabled = false
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_sql_database" "vibespace" {
  name            = "vibespace"
  instance        = google_sql_database_instance.db.name
  deletion_policy = "ABANDON"
}

resource "google_sql_database" "mlflow" {
  name            = "mlflow"
  instance        = google_sql_database_instance.db.name
  deletion_policy = "ABANDON"
}

# Passwords are ephemeral: generated during apply, written to Cloud SQL and Secret Manager through write-only
# arguments, and never stored in the Terraform state. Rotate by increasing var.db_password_version.
ephemeral "random_password" "app_db" {
  length  = 32
  special = false
}

ephemeral "random_password" "mlflow_db" {
  length  = 32
  special = false
}

resource "google_sql_user" "app" {
  name                = "vibespace_app"
  instance            = google_sql_database_instance.db.name
  password_wo         = ephemeral.random_password.app_db.result
  password_wo_version = var.db_password_version
  deletion_policy     = "ABANDON"
}

resource "google_sql_user" "mlflow" {
  name                = "mlflow"
  instance            = google_sql_database_instance.db.name
  password_wo         = ephemeral.random_password.mlflow_db.result
  password_wo_version = var.db_password_version
  deletion_policy     = "ABANDON"
}
