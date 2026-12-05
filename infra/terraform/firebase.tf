# Firebase in the existing project: web app (config for the React app, Part 5), Authentication on Identity Platform,
# and the Hosting site vibespace-app (content is deployed by Part 5, not here).
resource "google_firebase_project" "default" {
  provider = google-beta
  project  = var.project_id

  depends_on = [google_project_service.apis]
}

resource "google_firebase_web_app" "app" {
  provider        = google-beta
  project         = var.project_id
  display_name    = "VibeSpace web"
  deletion_policy = "ABANDON" # never delete the app (and its API key) from Terraform

  depends_on = [google_firebase_project.default]
}

data "google_firebase_web_app_config" "app" {
  provider   = google-beta
  project    = var.project_id
  web_app_id = google_firebase_web_app.app.app_id
}

resource "google_identity_platform_config" "auth" {
  project = var.project_id

  authorized_domains = concat(
    ["localhost", "${var.project_id}.firebaseapp.com", "${var.project_id}.web.app"],
    ["${var.hosting_site_id}.web.app", "${var.hosting_site_id}.firebaseapp.com"],
    var.app_domains, # the app is served by the API itself (Part 5b): production and staging Cloud Run hosts
  )

  # Google (its provider config is below) and email link (passwordless: password_required = false); phone stays off
  sign_in {
    allow_duplicate_emails = false

    email {
      enabled           = true
      password_required = false
    }

    phone_number {
      enabled = false
    }
  }

  depends_on = [google_firebase_project.default]
}

# Google sign-in needs an OAuth client, which Google only lets people create in the console. When the console has
# created it (Authentication > Sign-in method > Google > Enable), pass its id/secret through TF_VAR_ variables to
# manage it here too; until then this resource is skipped (see README, "Google sign-in").
resource "google_identity_platform_default_supported_idp_config" "google" {
  count         = var.google_oauth_client_id == "" ? 0 : 1
  project       = var.project_id
  idp_id        = "google.com"
  client_id     = var.google_oauth_client_id
  client_secret = var.google_oauth_client_secret
  enabled       = true

  depends_on = [google_identity_platform_config.auth]
}

resource "google_firebase_hosting_site" "app" {
  provider = google-beta
  project  = var.project_id
  site_id  = var.hosting_site_id
  app_id   = google_firebase_web_app.app.app_id

  depends_on = [google_firebase_project.default]
}

# Signs custom tokens for the staging smoke and load tests (IAM signBlob; no key is ever created). It has no roles;
# the API only accepts custom-token sign-ins for test uids (prefixes smoke- and loadtest-), so these tokens can never
# act as a real user.
resource "google_service_account" "smoke" {
  account_id   = "vibespace-smoke"
  display_name = "VibeSpace test-token signer"
  description  = "Signs Firebase custom tokens for staging smoke and load tests; no roles"
}

resource "google_service_account_iam_member" "smoke_token_creators" {
  for_each = {
    ci       = "serviceAccount:${local.ci_sa}"
    platform = local.team_user["platform"]
    release  = local.team_user["release"]
  }
  service_account_id = google_service_account.smoke.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = each.value
}
