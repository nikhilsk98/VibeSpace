# MLflow tracking server: private Cloud Run service (no allUsers), Cloud SQL "mlflow" database as backend store,
# gs://vibespace-mlflow-artifacts as artifact store (proxied by the server, so clients need only run.invoker).
# Reach it with: gcloud run services proxy vibespace-mlflow --region us-east1 --port 5000
resource "google_storage_bucket" "mlflow_artifacts" {
  name                        = "vibespace-mlflow-artifacts"
  location                    = upper(var.region)
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      with_state                 = "ARCHIVED" # noncurrent versions only
      days_since_noncurrent_time = 90
    }
    action {
      type = "Delete"
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_service_account" "mlflow" {
  account_id   = "vibespace-mlflow"
  display_name = "VibeSpace MLflow server"
  description  = "Runtime identity of the vibespace-mlflow Cloud Run service"
}

resource "google_cloud_run_v2_service" "mlflow" {
  name                = "vibespace-mlflow"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  labels              = local.labels

  template {
    service_account                  = google_service_account.mlflow.email
    max_instance_request_concurrency = 40
    timeout                          = "300s"

    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.db.connection_name]
      }
    }

    containers {
      image = "${local.images}/vibespace-mlflow:${var.mlflow_image_tag}"

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      env {
        name = "MLFLOW_BACKEND_STORE_URI"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.this["mlflow"].secret_id
            version = "latest"
          }
        }
      }
      env {
        name  = "MLFLOW_ARTIFACTS_DESTINATION"
        value = "${google_storage_bucket.mlflow_artifacts.url}/artifacts"
      }
      env {
        # Host-header allowlist of MLflow's DNS-rebinding protection: the Cloud Run URLs and local proxies
        name  = "MLFLOW_SERVER_ALLOWED_HOSTS"
        value = "vibespace-mlflow-*.run.app,localhost,localhost:*,127.0.0.1,127.0.0.1:*"
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      startup_probe {
        initial_delay_seconds = 5
        period_seconds        = 10
        timeout_seconds       = 5
        failure_threshold     = 24
        tcp_socket {
          port = 8080
        }
      }
    }
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_version.mlflow,
    google_secret_manager_secret_iam_member.accessors,
    google_project_iam_member.mlflow_sql_client,
  ]
}
