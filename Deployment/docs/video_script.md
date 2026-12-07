# Deployment video: shot list for v2.1 (7 to 9 minutes)

The video is recorded in **Google Cloud Shell**, a fresh VM with only `gcloud`, git and Python. It shows that
VibeSpace v2.1 is deployed by scripts end to end. Then it shows the live app, and the monitoring and retraining
loop behind it. Evidence links: [`retraining_evidence.md`](retraining_evidence.md),
[`requirements_checklist.md`](requirements_checklist.md).

## Before you record

- [ ] Warm the service, so that no cold start (about 50 s) shows on camera: `bash Deployment/deploy/demo_mode.sh on`.
      Afterwards run `bash Deployment/deploy/demo_mode.sh off` (one warm instance costs about $0.10–0.20 an hour).
- [ ] Sign-in tested once in the browser you record with (Google sign-in on the live URL).
- [ ] The live app in a private window (a fresh guest), at phone size (DevTools device toolbar, 390×844); the rest
      at full width. Browser zoom 110–125% so the terminal and the pages are readable.
- [ ] Trailer sound on: Profile → Trailers → sound (the deck always starts muted).
- [ ] Notifications off (macOS Focus, Slack, mail). Close unrelated tabs.
- [ ] Tabs ready:
      - GitHub Actions `deploy.yml` [run 47803358406](https://github.com/nikhilsk98/VibeSpace/actions/runs/47803358406) (the v2.1 canary)
      - the [monitor run](https://github.com/nikhilsk98/VibeSpace/actions/runs/47813810954), issues
        [#73](https://github.com/nikhilsk98/VibeSpace/issues/73), [#72](https://github.com/nikhilsk98/VibeSpace/issues/72),
        [#71](https://github.com/nikhilsk98/VibeSpace/issues/71), [#74](https://github.com/nikhilsk98/VibeSpace/issues/74), and the redeploy [run 47816862450](https://github.com/nikhilsk98/VibeSpace/actions/runs/47816862450)
      - Cloud Run `vibespace-api` (Revisions tab)
      - Cloud Monitoring dashboard `1b736411-e25b-4ce3-a405-67627850a2c3`
- [ ] Cloud Shell: an empty home folder (`cd ~ && rm -rf VibeSpace`), font size 16.

## Shot list

| Time | Shot | Commands / clicks | What to say |
|---|---|---|---|
| 0:00–0:30 | Title: the live app | open https://vibespace-api-jx7ktsdmqa-ue.a.run.app | "VibeSpace picks tonight's movie from your mood. This is v2.1, live on Google Cloud Run. Everything you'll see is deployed by scripts from this repo." |
| 0:30–1:15 | Fresh environment | Cloud Shell: `git clone https://github.com/nikhilsk98/VibeSpace.git && cd VibeSpace && git checkout v2.1` then `gcloud config set project vibespace-mlops` then `python3 -m venv Deployment/.venv && Deployment/.venv/bin/pip install -q pyyaml` | "A fresh Cloud Shell has only gcloud, git and Python. I clone the release tag, point gcloud at the project, and install the one Python package the canary needs." |
| 1:15–2:30 | One-command deploy | `bash Deployment/deploy/deploy.sh --dry-run` (scroll through the 8 steps) | "deploy.sh is the one command. It pulls the current champions from the model registry with checksums: the Movie DNA, the catalog DNA, the two-tower retriever and the ranker. It pulls the processed data with DVC, builds the image, migrates the database and loads the catalog. Then it deploys a revision with no traffic, smoke-tests it, and runs a canary: 10, 50, then 100 percent, with automatic rollback. The dry run prints the plan; the real run takes about 30 minutes, so here is the real one from CI." |
| 2:30–3:15 | The real canary | Actions tab: deploy run 47803358406 → job summary (canary table); Cloud Run Revisions tab: `vibespace-api-00027-dej` (v2.1) and then `vibespace-api-00031-rix` (the retrained model) at 100% | "Merging v2.1 into main deployed it: smoke test passed, the canary watched errors and latency in Cloud Monitoring at 10 and 50 percent, then promoted. Cloud Run shows the new revision at 100 percent, and the old one kept for rollback." |
| 3:15–4:00 | Verify with curl | `URL=https://vibespace-api-jx7ktsdmqa-ue.a.run.app` then `curl -s $URL/api/health`, `curl -s $URL/model-info`, `curl -s -X POST $URL/api/recommendations -H 'Content-Type: application/json' -d '{"moods":["cozy","laughing","thoughtful"],"count":5}' \| python3 -m json.tool \| head -40` | "Health is ok. /model-info lists the exact model versions being served. And a recommendation request with three moods returns cards with a match percent." |
| 4:00–5:30 | The live UI | phone size: Find my movie → pick Cozy, Laughing → swipe (a muted trailer plays) → like about 8 → meter → Reveal → match screen; then laptop size briefly | "As a guest I pick my moods and swipe trailers. The meter fills as my likes agree. The match shows the live match percent and why it fits, and where to watch it." |
| 5:30–6:15 | Monitoring | Cloud Monitoring dashboard (requests, latency, 5xx); Alerting (3 policies, uptime check) | "Every request is a structured log line. The dashboard and three alert policies watch errors, latency and uptime, and email the team." |
| 6:15–7:45 | Retraining loop | show [`retraining_evidence.md`](retraining_evidence.md) top to bottom; click through: monitor run (job summary, PSI table) → issue #73 "Retraining triggered" → the model-train run (validate, bias, promote or keep) → the redeploy run → issue #74 "New model deployed"; then #72 (recsys bias gate) | "I sent 200 normal and 200 skewed requests, labelled as simulation. The daily monitor found drift: PSI far above 0.2 on language, runtime and genres. It opened this issue and started retraining. The new model has to pass validation (38% better than the baseline) and a bias gate (22 slices within 1.25 times the overall error). It is promoted only if it is not worse than the champion; otherwise the champion stays, like the recommender in issue 72. This one was promoted and went out through the same canary." |
| 7:45–8:30 | Notifications and wrap-up | GitHub issues list (Retraining triggered, Recsys training, New model deployed); the email from the alert channel | "Each step notifies the team with an issue: retraining triggered, training result, new model deployed or rolled back. The replication guide and the checklist are in the repo. Thanks for watching." |

## After recording

- `bash Deployment/deploy/demo_mode.sh off`, then `bash Deployment/deploy/demo_mode.sh status` shows min instances 0.
- Upload the video and put its link in [`SUBMISSION.md`](SUBMISSION.md).
