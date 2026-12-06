# VibeSpace platform (Terraform)

Everything Phase 4 runs on in project `vibespace-mlops` (region `us-east1`), as code. The API that uses it is
described in [`Deployment/README.md`](../../Deployment/README.md) ("API v2 (contract C4)").

| Resource | Name | Purpose |
|---|---|---|
| Cloud SQL (Postgres 15, Enterprise, `db-f1-micro` by default (`var.db_tier`), 10 GB SSD, daily backups kept 7 days) | `vibespace-db` | API v2 data (database `vibespace`, user `vibespace_app`) and the MLflow backend store (database `mlflow`, user `mlflow`). Public IP with **no** authorised networks and TLS required: only the Cloud Run connector and the Cloud SQL Auth Proxy (IAM-checked) reach it |
| Upstash Redis (free tier, TLS, AWS `us-east-1`) | `vibespace-redis` | Sessions, rooms and rate limits |
| Secret Manager | `vibespace-db-url`, `vibespace-redis-url`, `mlflow-db-url` | Connection strings with generated passwords; mounted as environment variables on Cloud Run |
| Cloud Run | `vibespace-api-staging` | Staging API (min 0, max 2, 1 vCPU, 2 GiB, concurrency 40); public invoker, `/v2` is protected by Firebase Auth |
| Cloud Run | `vibespace-mlflow` | MLflow 3.18 tracking server with proxied artifacts (private: invoker for the team and `vibespace-ci`) |
| Cloud Storage | `vibespace-mlflow-artifacts` | MLflow artifacts (versioned, noncurrent versions deleted after 90 days) |
| Cloud Storage (imported) | `vibespace-dvc-nsk` | DVC remote: versioning on, noncurrent versions deleted after 30 days |
| Firebase | project, web app, Identity Platform (Auth), Hosting site `vibespace-web` | Sign-in for the web app (Part 5) and its hosting |
| Service accounts | `vibespace-mlflow`, `vibespace-smoke` | MLflow server identity; signer of the staging test users' custom tokens (no roles, no keys) |
| IAM (additive `*_iam_member` only) | see `iam.tf` | Runtime, CI and team grants listed below |
| APIs | `apis.tf` | Cloud SQL Admin, Run, Secret Manager, IAM Credentials, Firebase, Identity Toolkit, Hosting, Trace, Resource Manager |

**Not managed here, never touched:** the production service `vibespace-api` and its monitoring, Artifact
Registry contents, the contents of existing buckets, the Workload Identity pool, and every IAM binding that
existed before (the few this code manages were imported, not recreated, and are protected with
`prevent_destroy`).

## Layout

```text
infra/terraform/
├── bootstrap/            one-time: the versioned state bucket gs://vibespace-tf-state (local state, copied to the bucket)
├── versions.tf           Terraform >= 1.11, providers, GCS backend (prefix platform)
├── providers.tf          google, google-beta (quota billed to the project), upstash (credentials from .env)
├── variables.tf          inputs; team emails come from terraform.tfvars (untracked, a copy lives in the state bucket)
├── main.tf               shared locals (labels, service accounts, image path)
├── apis.tf  cloudsql.tf  redis.tf  secrets.tf  mlflow.tf  run_staging.tf  firebase.tf  dvc_bucket.tf  iam.tf
├── outputs.tf            connection name, URLs, secret ids, Firebase web config
├── terraform.tfvars.example
└── .tflint.hcl           tflint: recommended preset + Google ruleset
```

The MLflow image is built from [`infra/mlflow/`](../mlflow/) (`bash infra/mlflow/build.sh`: Cloud Build, tag =
MLflow version + content hash of the Dockerfile, entrypoint and requirements; skipped when the tag exists). The
tag is `var.mlflow_image_tag`.

## Use it

Needs Terraform >= 1.11 (tested with 1.16.4), tflint, gcloud, and Application Default Credentials of a person
with the Phase 4 platform roles (`gcloud auth application-default login`).

```bash
cd infra/terraform
gcloud storage cp gs://vibespace-tf-state/config/terraform.tfvars terraform.tfvars   # team emails (untracked)
cat > .env <<'EOF'                      # untracked; Upstash console -> Account -> Management API
UPSTASH_EMAIL=...
UPSTASH_API_KEY=...
EOF
set -a && . ./.env && set +a

terraform init
terraform fmt -check -recursive && terraform validate && tflint --init && tflint
terraform plan -out tfplan               # expect "No changes" on a clean checkout
terraform apply tfplan
terraform output                         # URLs, connection name, Firebase web config
```

**First time only (already done for this project):** `cd bootstrap && terraform init && terraform apply`,
then `gcloud storage cp terraform.tfstate gs://vibespace-tf-state/bootstrap/terraform.tfstate` and upload the
real `terraform.tfvars` to `gs://vibespace-tf-state/config/`.

## Secrets

Database passwords are `ephemeral` random values written with write-only arguments (`password_wo`,
`secret_data_wo`): they exist in Cloud SQL and Secret Manager, never in the Terraform state or in any file.
Rotate them by bumping `db_password_version` (Cloud SQL users and the two database secrets) or
`redis_secret_version` (the Redis secret) and applying; new Cloud Run revisions pick the new versions up
(`gcloud run services update vibespace-api-staging --region us-east1` forces one). The Upstash API key
stays in `.env`. No service-account key exists anywhere: CI uses Workload Identity Federation, the staging test
users' tokens are signed through the IAM Credentials API.

## Staging service and deploys

Terraform owns the service's configuration (service account, scaling, secrets, Cloud SQL volume, environment)
but ignores its image: [`Deployment/deploy/deploy_staging.sh`](../../Deployment/deploy/deploy_staging.sh) (or
the `deploy-staging` workflow) deploys new images, so a later `terraform plan` stays clean. Extra environment
variables go in `var.staging_env` (for example `RETRIEVER = "two_tower"` once Part 3's bundle path is set).

## MLflow

```bash
export MLFLOW_TRACKING_URI="$(terraform output -raw mlflow_url)"
export MLFLOW_TRACKING_TOKEN="$(gcloud auth print-identity-token)"   # the service is private
python -c "import mlflow; print(mlflow.search_experiments())"
```

Artifacts go through the server (`--serve-artifacts`), so clients need no bucket access. The first request
after an idle period waits for a cold start (about 25 s).

## Firebase

Identity Platform is enabled with email and phone sign-in off. **Google sign-in needs one console click**
(Firebase console -> Authentication -> Sign-in method -> Google -> Enable), because Google creates its OAuth
client only through the console; alternatively put an OAuth client id and secret in `terraform.tfvars`
(`google_oauth_client_id`, `google_oauth_client_secret`) and apply. Authorised domains include
`vibespace-web.web.app` and `vibespace-web.firebaseapp.com`. The web app's config (API key, auth domain, app id;
public values) is `terraform output firebase_web_config`.

**Live state (checked 2026-12-06 with the Identity Toolkit admin API, not through Terraform):** applying
`firebase.tf` needs the Upstash credentials (`providers.tf`), so the live project was checked directly.
Authorised domains already include both Cloud Run hosts of production
(`vibespace-api-jx7ktsdmqa-ue.a.run.app`, `vibespace-api-218127030715.us-east1.run.app`) and staging
(`vibespace-api-staging-jx7ktsdmqa-ue.a.run.app`, `vibespace-api-staging-218127030715.us-east1.run.app`); email
link (passwordless) sign-in is on: an `EMAIL_SIGNIN` link is issued for both hosts and refused for an unlisted
domain. The Google provider was **not** configured (`createAuthUri` for `google.com` answered
`OPERATION_NOT_ALLOWED`); it was enabled in the console the same day, and `createAuthUri` now returns a Google
OAuth URL for both hosts. To re-check:

```bash
T=$(gcloud auth print-access-token)
curl -s -H "Authorization: Bearer $T" -H "x-goog-user-project: vibespace-mlops" \
  https://identitytoolkit.googleapis.com/admin/v2/projects/vibespace-mlops/defaultSupportedIdpConfigs   # google.com listed and enabled
```

## IAM managed here

| Who | Roles |
|---|---|
| `vibespace-run` (Cloud Run runtime) | `cloudsql.client`, `cloudtrace.agent`; secret accessor on `vibespace-db-url` and `vibespace-redis-url` |
| `vibespace-mlflow` | `cloudsql.client`; secret accessor on `mlflow-db-url`; object admin on the MLflow artifact bucket |
| `vibespace-ci` (GitHub Actions) | `cloudsql.client`; secret accessor on `vibespace-db-url`; token creator on `vibespace-smoke`; MLflow invoker |
| Data owner (Part 1) | object user on the DVC bucket (imported) |
| Model owner (Part 2) | object user on the registry bucket, writer on `vibespace-models` (both imported) |
| Platform owner (Part 4) | the existing platform roles (imported); `iam.serviceAccountAdmin` (needed to manage the service-account grants above); token creator on `vibespace-smoke` |
| Release owner (Part 5) | `roles/editor` (team resilience), `cloudsql.client`, secret accessor on the database and Redis secrets, token creator on `vibespace-smoke` |
| Team | MLflow invoker |

## Cost

At list prices, about **$10 a month** on top of what the project already pays: Cloud SQL `db-f1-micro`
about $7.70, 10 GB SSD about $1.70, backups well under $1; Cloud Run (both services scale to zero), Secret
Manager (3 secrets), Cloud Trace (10% sampling), MLflow artifacts and staging images cents; Upstash, Firebase
Auth and Hosting free tiers. Confirm in Billing reports after the first week. The budget alert is the
project owner's to change (billing permissions): "VibeSpace MLOps budget" is $25/month since 2026-12-06 (alerts at
50%, 90% and 100% of actual spend).

**Capacity.** `db-f1-micro` is shared-core. It bursts, then is capped near its baseline CPU. In the staging load
test (50 users) the API ran at about 24 req/s with a p95 of about 400 ms for the first ~100 s, then slowed down
once the database was capped (numbers in `Deployment/README.md`, "Load test"). For sustained traffic, set
`db_tier = "db-g1-small"` (about +$17/month) or a dedicated core (`db-custom-1-3840`, about +$40/month) in
`terraform.tfvars` and apply. The tier change restarts the instance (a few minutes of downtime).

## Troubleshooting

- `Error 403 ... quota project`: run `gcloud auth application-default set-quota-project vibespace-mlops`.
- Upstash `401`: `.env` not loaded in this shell (`set -a && . ./.env && set +a`).
- MLflow `403`: send an identity token (`MLFLOW_TRACKING_TOKEN`); only the team and CI may invoke it.
- A plan that wants to replace `vibespace-db`: stop. `deletion_protection` is on for a reason; check what
  changed in `cloudsql.tf`.
