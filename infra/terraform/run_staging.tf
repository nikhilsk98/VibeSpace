# Staging API (vibespace-api-staging): the v1 + v2 image deployed by Deployment/deploy/deploy_staging.sh.
# Terraform owns the configuration (identity, Cloud SQL, secrets, environment, scaling); the image is changed by
# deployments, so it is ignored here. Public invoker: /v2 is protected by Firebase Authentication and rate limits.
resource "google_cloud_run_v2_service" "staging" {
  name                = "vibespace-api-staging"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  labels              = merge(local.labels, { env = "staging" })

  template {
    service_account                  = local.run_sa
    max_instance_request_concurrency = 40
    timeout                          = "60s"

    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.db.connection_name]
      }
    }

    containers {
      image = var.staging_image

      resources {
        limits = {
          cpu    = "1"
          memory = "2Gi"
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      dynamic "env" {
        for_each = merge({
          VIBESPACE_ENV       = "staging"
          VIBESPACE_V1        = "lazy" # v1 model loads after /api and /v2 are up (shorter cold starts)
          FIREBASE_PROJECT_ID = var.project_id
          TRACING             = "cloud_trace"
          TRACE_SAMPLE_RATIO  = "0.1"
          # public Firebase web config for the browser (GET /api/config), not secrets
          FIREBASE_WEB_API_KEY = data.google_firebase_web_app_config.app.api_key
          FIREBASE_WEB_APP_ID  = google_firebase_web_app.app.app_id
        }, var.staging_env)
        content {
          name  = env.key
          value = env.value
        }
      }

      env {
        name = "DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.this["db"].secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "REDIS_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.this["redis"].secret_id
            version = "latest"
          }
        }
      }
      # Part 5b: TMDB (provider refresh) and OMDb (IMDb ratings) keys; the browser never sees them
      dynamic "env" {
        for_each = { TMDB_API_KEY = "tmdb", OMDB_API_KEY = "omdb" }
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.app_keys[env.value].secret_id
              version = "latest"
            }
          }
        }
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      # TCP: uvicorn opens the port only after the app's startup (catalog, models) has finished
      startup_probe {
        initial_delay_seconds = 0
        period_seconds        = 5
        timeout_seconds       = 3
        failure_threshold     = 48
        tcp_socket {
          port = 8080
        }
      }
    }
  }

  lifecycle {
    ignore_changes = [
      client,
      client_version,
      template[0].containers[0].image,
      template[0].revision,
    ]
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_version.db,
    google_secret_manager_secret_version.redis,
    google_secret_manager_secret_iam_member.accessors,
    google_secret_manager_secret_iam_member.app_keys,
    google_project_iam_member.run_sa,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "staging_public" {
  name     = google_cloud_run_v2_service.staging.name
  location = google_cloud_run_v2_service.staging.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

resource "google_cloud_run_v2_service_iam_member" "mlflow_invokers" {
  for_each = merge(local.team_user, { ci = "serviceAccount:${local.ci_sa}" })
  name     = google_cloud_run_v2_service.mlflow.name
  location = google_cloud_run_v2_service.mlflow.location
  role     = "roles/run.invoker"
  member   = each.value
}
