# After the team push: first runs, checks and the video

Everything below needs GitHub, so it happens after the six feature branches are pushed and merged. The
order and branch names are in the team's push manifest. Google Cloud is already set up: the service is
live, and the monitoring resources and IAM roles exist. Commands use the GitHub CLI (`gh`) from the repo
root; each one has an equivalent in the GitHub web UI.

## 1. Push and merge (in this order)

| Order | Branch | Content |
|---|---|---|
| 1 | `feature/deploy-scripts-docs` | deploy scripts, README, docs, shared test setup |
| 2 | `feature/serving-predict` | model loading, `/predict`, `/model-info`, schemas, champion pull |
| 3 | `feature/drift-retraining` | drift/decay monitor, notifications, `monitor.yml` |
| 4 | `feature/service-monitoring` | Cloud Monitoring setup, structured logs, traffic simulator |
| 5 | `feature/deploy-cicd` | Dockerfile, requirements, smoke test, `deploy.yml`, `app/main.py` |
| 6 | `feature/recommend-web` | recommendations, mood mapping, catalog DNA, web page |

```bash
# for each branch, in order (one PR per branch, merged into main)
gh pr create --base main --head feature/deploy-scripts-docs --title "Deployment: scripts and docs" --body "Deployment phase, part 1 of 6"
gh pr merge --merge <PR number>
```

The full test suite passes only when all six are merged, because the tests share fixtures across the
parts. `deploy.yml` starts on every merge into `main` that touches `Deployment/**`. Its concurrency group
runs these one at a time. The run after the last merge is the one that counts. Earlier runs stop in the
**lint and tests** job, because files from the later branches are still missing. The deploy job is then
skipped and the live service is left untouched.

## 2. Confirm the repository settings

```bash
gh variable list    # must show GCP_WORKLOAD_IDENTITY_PROVIDER and GCP_SERVICE_ACCOUNT (already used by model-train)
gh secret list      # SLACK_WEBHOOK_URL is optional
```

`GCP_SERVICE_ACCOUNT` must be `vibespace-ci@vibespace-mlops.iam.gserviceaccount.com`. Its deploy and monitor
roles were granted by `Deployment/deploy/gcp_setup_deploy.sh`. Check them with:

```bash
gcloud projects get-iam-policy vibespace-mlops --flatten=bindings --filter="bindings.members:vibespace-ci@" --format="value(bindings.role)"
# expected to include roles/run.developer and roles/logging.viewer
```

Optional Slack messages:

```bash
gh secret set SLACK_WEBHOOK_URL     # paste the incoming-webhook URL when asked; never commit it
```

Settings, then Actions, then General, then **Workflow permissions** must allow workflows to create issues
(the default "Read and write permissions", or "Read repository contents" plus the `issues: write` the
workflows request). If issues are not created, check this setting first.

## 3. First `deploy.yml` run

```bash
gh workflow run deploy.yml --ref main -f dry_run=true     # plan only
gh run watch "$(gh run list --workflow deploy.yml --limit 1 --json databaseId --jq '.[0].databaseId')"
gh workflow run deploy.yml --ref main -f force=true       # real deploy through CI (buildx image, smoke test, traffic)
```

Expected result:

- The job summary shows "deployed" with the smoke-check table.
- A new issue "New model deployed: v20261123-005112-62822a4" is opened.
- `gcloud run revisions list --service vibespace-api --region us-east1` shows the new revision serving 100%.

## 4. First `monitor.yml` run (real traffic, no retraining)

```bash
gh workflow run monitor.yml --ref main -f trigger_retraining=false
```

With little real traffic, the decision is `insufficient_data` (fewer than 200 `/predict` requests), which is
expected. Download the report with `gh run download <run id> -n monitor-report`.

## 5. Drift demo end to end (retraining, then redeploy)

```bash
cd Deployment
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
URL=https://vibespace-api-jx7ktsdmqa-ue.a.run.app
.venv/bin/python -m monitoring.simulate_traffic --url $URL --mode skewed --n 220     # SIMULATION, about 1 minute
cd ..
gh workflow run monitor.yml --ref main -f simulation=skewed -f since="$START"
```

Expected chain of events:

1. `monitor` decides drift and exits with 2, which is a decision, not an error. Its job summary lists the
   PSI values.
2. Issue "Retraining triggered: PSI language_group ... > 0.2; ..." is opened.
3. `model-train` starts by workflow_dispatch and runs train, validate, bias and promote. Retraining on
   unchanged data gives a similar model, so the result may be "not promoted". The old champion then stays,
   and no deploy starts. When a new champion is promoted, model-train starts `deploy` itself
   (`gh workflow run deploy.yml`), which rolls it out and opens "New model deployed: ...".

Check the issues:

```bash
gh issue list --search "Retraining triggered in:title"
gh issue list --search "New model deployed in:title"
gh run list --workflow model-train.yml --limit 3
gh run list --workflow deploy.yml --limit 3
```

Close the demo issues afterwards with `gh issue close <number> --comment "SIMULATION demo"`.

## 6. Record the video

Follow [`video_script.md`](video_script.md) (6 to 8 minutes, Google Cloud Shell). Do steps 3 to 5 above
first, so the Actions and Issues pages have real runs to show.

## 7. Later

- **Remove the demo deploy noise.** Old revisions with 0% traffic cost nothing. To delete them:
  `gcloud run revisions list --service vibespace-api --region us-east1`, then
  `gcloud run revisions delete <name> --region us-east1`.
- **Turn everything off after grading.** `gcloud run services delete vibespace-api --region us-east1`.
  Delete the alert policies, the uptime check and the dashboard listed in
  `Deployment/deploy/monitoring/resources.json`, which `setup_monitoring.sh` writes locally.
