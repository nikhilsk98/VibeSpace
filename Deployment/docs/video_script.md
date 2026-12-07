# Deployment video: recording plan, v2 (6 to 8 minutes)

The video shows the v2 product first, then the MLOps evidence behind it: a guest evening from mood to match on
the live app, then the GitHub Actions runs, the drift → retraining → deployed issues and the canary. The fresh
environment part uses **Google Cloud Shell**, a new VM with only `gcloud`, git and Python, to show that the
deployment is scripted end to end. Record after the team push (see [`after_push.md`](after_push.md)), so the
GitHub pages show the real workflows.

**Before recording**
- Open the tabs listed in the last column below: the live app in a private window (a fresh guest, no saved
  session), at phone size (DevTools device toolbar, 390×844) for the app part and full width for the rest.
- Sound on for trailers: Profile → Trailers → sound (the deck always starts muted).
- In Cloud Shell, run `gcloud config set project vibespace-mlops` and `cd ~ && rm -rf VibeSpace`.
- Make the font large (Cloud Shell: gear icon, then Terminal preferences, then Text size Large). Record 1080p
  with a headset microphone.
- The image build takes about 4 minutes. Keep recording, but cut or speed up that part (2 to 4x) in the edit
  and say so on screen.

## Shot list

| Time | Shot | Commands / actions | What to say | Tab |
|---|---|---|---|---|
| 0:00 to 0:20 | Title | The live app's landing page | "VibeSpace finds one movie for how you want to feel tonight. A Movie DNA model scores every film on 12 feelings, a two-tower model and a ranker learn from your swipes, and everything is released through a monitored canary. No LLMs anywhere." | App |
| 0:20 to 0:50 | Guest and mood | **Find my movie** → pick **Cozy** and **Laughing** → optionally "right now: stressed" → **Start swiping** | "No account needed: a guest starts at once. The moods become a target Movie DNA through mapping v1." | App |
| 0:50 to 2:00 | Swipe with trailers | Let the top card's muted trailer play; tap the trailer pill to unmute. Swipe right (like), left (pass), up (super like) and down (**Seen it** → "Loved it"). Open the meter pill and read the reason sentence | "Each card plays its trailer inline and cookieless. Every swipe re-ranks the cards behind the top one. A movie I've already seen never comes back, on the deck or as the match. The meter shows how sure we are, and why." | App |
| 2:00 to 2:40 | Match | Keep liking until the match reveals itself (or **Reveal my match now**): the reveal, match percent, "why it fits", where to watch, runners-up | "When the meter is ready, the match is revealed: the movie that fits the mood best, why, and where I can stream it." | App |
| 2:40 to 3:10 | Details | Open the match → trailer, IMDb/TMDB ratings, cast, providers, "More like this" | "Details has everything to decide: trailer, ratings, cast, providers and similar movies." | App |
| 3:10 to 3:40 | Matches and Profile | **Matches** → Tonight (pinned match, runners-up, likes); **Profile** → services, theme, **How VibeSpace works** with the About line of model versions | "Tonight keeps the evening together. Profile shows which models are serving right now." | App |
| 3:40 to 4:30 | Fresh environment and deploy | Cloud Shell: `git clone https://github.com/nikhilsk98/VibeSpace.git && cd VibeSpace`, `bash Deployment/deploy/gcp_setup_deploy.sh`, then `bash Deployment/deploy/deploy.sh --dry-run` (or the full deploy, sped up) | "From a brand-new Cloud Shell, two scripts set up least-privilege access and deploy. deploy.sh pulls every champion from the registry (Movie DNA, catalog DNA, two-tower, ranker), checks their hashes and builds one image with the API and the web app." | Cloud Shell |
| 4:30 to 5:20 | Actions runs | GitHub → Actions: **frontend-ci** and **deployment-ci** on a pull request (lint, types, tests, Playwright), then **deploy** on `main` with its job summary | "Every pull request into main runs lint, type checks, unit, contract and integration tests and Playwright on phone and laptop. Only deploy.yml deploys, and only from main." | GitHub |
| 5:20 to 6:20 | Drift → retraining → deployed | Actions → **monitor**: a run with drift detected; Issues: "Retraining triggered: …"; Actions → **model-train** / **recsys-train**: the dispatched run with gates passing; Issues: "New model deployed" | "Every day monitor.yml checks input drift, model decay, like-rate and online NDCG from real swipes. Crossing a threshold opens an issue and starts retraining. A new champion has to pass the validation and bias gates, and then deploy.yml ships it." | GitHub |
| 6:20 to 7:20 | The canary | The deploy run's canary log: 10% → 50% → 100%, each step judged on probes and Cloud Monitoring (5xx share, p95 against the stable revision); then Cloud Run → Revisions: the traffic split; Monitoring → dashboard **VibeSpace API** and the alert policies | "The new revision starts with no traffic and must pass a smoke test. It then gets 10%, 50% and 100% of traffic, ten minutes each, compared with the stable revision on Cloud Monitoring. A breach rolls back automatically and opens an issue." | GitHub, Cloud Run, Monitoring |
| 7:20 to 7:50 | Wrap-up | `docs/presentation_numbers.md` | "61 thousand movies, 29 thousand with trailers, three models behind gates, and every release through the canary. All of it is scripted, tested and documented in the repository." | GitHub |

## Notes

- Use a private window for the app part, so the guest starts fresh and the tutorial and the mood check appear.
- If the meter is not ready after a few likes, use **Reveal my match now** from the meter sheet; that is part
  of the product too.
- `deploy.sh --dry-run` prints the full plan without changing anything; use it if the full deploy would make
  the video too long, and point to a real **deploy** run on GitHub instead.
- Do not show the Cloud Shell credentials, `gcloud auth print-access-token` output, Secret Manager values or
  the alert channel addresses.
