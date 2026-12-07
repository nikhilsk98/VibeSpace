# Fresh-environment run (v2.1)

The [README "Replicate from scratch"](../README.md#replicate-from-scratch-cloud-shell) steps were run in a clean
container on 2026-12-07. The run went from `git clone` to a successful `deploy.sh --dry-run`, then ran the
read-only verification against production.

**Environment:**
- Image: `google/cloud-sdk:slim` (Google Cloud SDK 594.0.1), with nothing else installed beforehand.
- Working directory: an empty tmpfs.
- Credentials: application-default credentials and a short-lived access token, both mounted read-only. They were
  never printed, and the transcript contains no token.

| # | Step | Command | Time | Result |
|---|---|---|---|---|
| 0 | Tools | `apt-get update && apt-get install -y git curl python3 python3-venv` | 9 s | git 2.47.3, Python 3.13.5 |
| 1 | Clone | `git clone https://github.com/nikhilsk98/VibeSpace.git && cd VibeSpace && git checkout v2.1` | 1 s | `e7f2cd7` |
| 2 | Project | `gcloud config set project vibespace-mlops` | 1 s | `vibespace-api`, `vibespace-api-staging` and `vibespace-mlflow` listed |
| 2b | Canary deps | `python3 -m venv Deployment/.venv && Deployment/.venv/bin/pip install -q pyyaml` | 3 s | PyYAML installed |
| 3 | Deploy plan | `bash Deployment/deploy/deploy.sh --dry-run` | 6 s | 8/8 steps planned; would deploy `v20261207-104804-e7f2cd7` |
| 4 | Health | `curl -s $URL/api/health` | 1 s | `status: ok`, 61,404 movies, retriever `two_tower`, ranker `score` |
| 5 | Models | `curl -s $URL/model-info` | <1 s | movie_dna and catalog_dna `v20261207-104804-e7f2cd7`, two_tower `v20261205-072351-da68598`, ranker `v20261205-181122-d85759e`; no fallbacks |
| 6 | Recommendations | `curl -X POST $URL/api/recommendations` with moods `cozy`, `laughing`, `thoughtful` | 3 s | 5 cards (90% Love, Simon; 85% 10 Years; 83% Rocketman; 81% Christopher Robin; 76% Happy Death Day) |
| 7 | UI | `curl -s -o /dev/null -w '%{http_code}' $URL/` | <1 s | `200 text/html` |

Total time was 25 s. The 30-minute part, the real build and the canary, is not repeated here. The
same commands deploy production from CI: [deploy run 47803358406](https://github.com/nikhilsk98/VibeSpace/actions/runs/47803358406)
promoted `vibespace-api-00027-dej` through 10% → 50% → 100% (issue
[#71](https://github.com/nikhilsk98/VibeSpace/issues/71)).

## The dry-run plan (step 3)

1. Prerequisites: gcloud, curl, the project, the region and the canary's Python.
2. Champion bundles from the model registry: Movie DNA, catalog DNA, two-tower and ranker, with checksums verified
   (`scripts/pull_champion.py`, `scripts/pull_recsys.py`).
3. Processed catalog data from DVC (`gs://vibespace-dvc-nsk`).
4. Stage the build context.
5. Build and push `vibespace-images/vibespace-api:<version>-<sha>`. 5b: migrations, catalog and movie details
   through the Cloud SQL Auth Proxy.
6. Deploy a new revision with no traffic and the tag `candidate`. It has Cloud SQL, the four Secret Manager
   secrets, `RETRIEVER=two_tower` and `RANKER=score`.
7. Smoke test on the tagged URL.
8. Traffic:
   - pass: the canary `deploy/canary.py`;
   - canary breach: back to the stable revision, exit 3;
   - smoke failure: traffic unchanged, exit 1.

## What the run changed in the guide

The first attempt stopped at step 3 with `the canary needs PyYAML`. A clean machine has no PyYAML, and
`deploy/canary.py` needs it. The README now creates `Deployment/.venv` with PyYAML (step 2b), and `deploy.sh`
picks that environment up by itself. The second attempt, shown in the table, passed every step the first
time.
