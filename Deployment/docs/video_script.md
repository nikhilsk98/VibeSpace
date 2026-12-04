# Deployment video: recording plan (6 to 8 minutes)

The course asks for a video of the whole deployment in a fresh environment with no prior installation.
**Google Cloud Shell** is that environment: a new VM with only `gcloud`, git and Python. Record after the
team push (see [`after_push.md`](after_push.md)), so the clone and the GitHub pages show the real
workflows.

**Before recording**
- Open the browser tabs listed in the last column below.
- In Cloud Shell, run `gcloud config set project vibespace-mlops` and `cd ~ && rm -rf VibeSpace`. A clean
  home directory makes the clone visibly fresh.
- Make the font large (Cloud Shell: gear icon, then Terminal preferences, then Text size Large). Record
  1080p with a headset microphone.
- The image build takes about 4 minutes. Keep recording, but cut or speed up that part (2 to 4x) in the
  edit and say so on screen.

## Shot list

| Time | Shot | Commands / actions | What to say | Tab |
|---|---|---|---|---|
| 0:00 to 0:30 | Title and goal | Show the root README "Deployment" section | "VibeSpace predicts a 12-dimensional Movie DNA for any film and recommends movies for a mood. This video deploys the champion model to Google Cloud Run from a fresh Cloud Shell, then shows CI/CD, monitoring, drift detection and automatic retraining." | GitHub repo |
| 0:30 to 0:50 | Fresh environment | Open Cloud Shell. `python3 --version; docker --version 2>/dev/null; ls ~` | "This is a brand-new Cloud Shell: only gcloud, git and Python. Nothing from the project is installed." | Cloud Shell |
| 0:50 to 1:10 | Clone | `git clone https://github.com/nikhilsk98/VibeSpace.git && cd VibeSpace && ls Deployment` | "The Deployment folder holds the API, the deploy and monitoring scripts, and the two workflows." | Cloud Shell |
| 1:10 to 1:50 | One-time setup | `bash Deployment/deploy/gcp_setup_deploy.sh` | "This idempotent script enables the APIs and creates a runtime service account with no roles at all. It grants the CI account only what deployment needs, each role scoped to one resource where possible. Running it twice changes nothing." | Cloud Shell |
| 1:50 to 3:00 | Deploy | `bash Deployment/deploy/deploy.sh` (speed up the build) | "deploy.sh pulls the current champion from our model registry and checks its sha256. It pulls the versioned data with DVC and builds the image with Cloud Build. The model, the encoder and the catalog DNA are baked in, and the build fails if serving features differ from training. The new revision starts with zero traffic and a tag. The smoke test hits the tagged URL, and only when it passes does the revision get 100% of the traffic." Point at step 7 "Smoke test passed" and step 8 "DEPLOYED". | Cloud Shell |
| 3:00 to 3:40 | Web page | Open the live URL; click **Cozy**, choose current mood **stressed**, show the cards with posters, trailer links and the "why" lines; scroll to the DNA predictor and paste a plot | "Each card explains which DNA dimensions matched the mood. Results are re-ranked for diversity so you don't get five near-identical films." | live URL |
| 3:40 to 4:10 | API | `URL=$(gcloud run services describe vibespace-api --region us-east1 --format='value(status.url)')`, then the `/predict` and `/recommend` curl calls from the Deployment README, then `curl -s $URL/model-info \| head -c 300` | "The same API serves scripts: 12 scores between 0 and 1, the model version and a request id that also appears in the logs." | Cloud Shell |
| 4:10 to 4:40 | Revisions and traffic | Cloud Run console, Revisions tab: show the tagged revisions and the 100% traffic line | "Every deploy is an immutable revision. Rollback is one traffic switch." | Cloud Run |
| 4:40 to 5:20 | Monitoring | Monitoring, Dashboards, **VibeSpace API**: requests, p50/p95 latency, 5xx, instances, memory, startup latency. Then Alerting: the 3 policies. Then Uptime checks: `/health` green from 3 regions | "Alerts email us when 5xx errors pass 5% over 5 minutes, p95 latency passes 3 seconds over 10 minutes, or the uptime check fails." | Monitoring |
| 5:20 to 6:20 | Drift demo | `cd Deployment && python3 -m venv .venv-monitor && .venv-monitor/bin/pip install -q -r requirements-monitor.txt`, then `.venv-monitor/bin/python -m monitoring.simulate_traffic --url $URL --mode skewed --n 220` (it uses the catalog that deploy.sh pulled with DVC). After about 1 minute: `.venv-monitor/bin/python -m monitoring.monitor --since <start> --simulation skewed --out out; echo exit=$?` | "This is labelled SIMULATION traffic: non-English dramas, 45 minutes longer, from the 1950s. The monitor compares it with the training data: PSI per feature, Evidently's drift test and the shift in predicted DNA. The decision is drift, with exit code 2." Show the `reasons` list and open `out/report.html` (Cloud Shell, Web preview, or download). | Cloud Shell |
| 6:20 to 7:00 | Retraining trigger | GitHub, Actions, **monitor**: the run triggered in [`after_push.md`](after_push.md) step 5, with its summary and artifact. Issues: "Retraining triggered: ...". Actions, **model-train**: the dispatched run. Actions, **deploy**: the run that followed | "On drift or decay the daily monitor opens an issue and starts model-train. That pipeline retrains, validates and checks bias, and promotes only a better model. A new champion triggers deploy, with the same smoke test and rollback." | GitHub |
| 7:00 to 7:40 | Rollback demo | `bash deploy/deploy.sh --skip-build --image-tag <tag from step 5> --tag test-broken --set-env VIBESPACE_FAIL_HEALTH=1`, then the Revisions tab | "This TEST revision is deliberately broken: its health check returns 503. The smoke test fails, deploy.sh exits with 1, and traffic never leaves the good revision." Afterwards: `gcloud run services update-traffic vibespace-api --region us-east1 --remove-tags test-broken` (deploy.sh already does this) | Cloud Shell, Cloud Run |
| 7:40 to 8:00 | Wrap-up | Show the Deployment README Costs table | "It scales to zero, costs about one to two dollars a month, and every step is scripted and documented in Deployment/README.md." | GitHub |

## Notes

- If `deploy.sh` finds the service already serving the champion, it still deploys, because `--if-changed`
  is used only by CI. That is fine for the video.
- The rollback demo needs the image tag printed in step 5 of `deploy.sh`
  (`vibespace-api:<version>-<commit>`), or `--skip-build` with `--image-tag`.
- Cut the TEST revision out of the console afterwards (see Deployment/README.md, Troubleshooting).
- Do not show the Cloud Shell credentials, `gcloud auth print-access-token` output or the Slack webhook.
