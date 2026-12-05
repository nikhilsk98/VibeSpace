# Part 5b: the two API keys of the app layer. The secrets and their values were created with gcloud (values never
# pass through Terraform); these blocks adopt the secrets and their accessor grants, so an apply changes nothing.
#   vibespace-tmdb-key: TMDB (catalog enrichment and the daily provider refresh)
#   vibespace-omdb-key: OMDb (IMDb ratings on the details page)
locals {
  app_keys = {
    tmdb = "vibespace-tmdb-key"
    omdb = "vibespace-omdb-key"
  }
  app_key_accessors = {
    tmdb_run = { secret = "tmdb", member = "serviceAccount:${local.run_sa}" }
    omdb_run = { secret = "omdb", member = "serviceAccount:${local.run_sa}" }
    tmdb_ci  = { secret = "tmdb", member = "serviceAccount:${local.ci_sa}" }
    omdb_ci  = { secret = "omdb", member = "serviceAccount:${local.ci_sa}" }
  }
}

import {
  for_each = local.app_keys
  to       = google_secret_manager_secret.app_keys[each.key]
  id       = "projects/${var.project_id}/secrets/${each.value}"
}

resource "google_secret_manager_secret" "app_keys" {
  for_each  = local.app_keys
  secret_id = each.value
  labels    = local.labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

import {
  for_each = local.app_key_accessors
  to       = google_secret_manager_secret_iam_member.app_keys[each.key]
  id       = "projects/${var.project_id}/secrets/${local.app_keys[each.value.secret]} roles/secretmanager.secretAccessor ${each.value.member}"
}

resource "google_secret_manager_secret_iam_member" "app_keys" {
  for_each  = local.app_key_accessors
  secret_id = google_secret_manager_secret.app_keys[each.value.secret].id
  role      = "roles/secretmanager.secretAccessor"
  member    = each.value.member
}
