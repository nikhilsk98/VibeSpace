# Retraining evidence: live monitoring → retraining → redeploy loop

These loops ran on the production service <https://vibespace-api-jx7ktsdmqa-ue.a.run.app>. Every simulated request
carries `X-VibeSpace-Simulation` and is labelled in the logs, so real traffic is never mixed in.

## Loop 3 (v2.1, 2026-12-07): drift → retrain → promoted → canary redeploy

| # | Step | Link | Result |
|---|---|---|---|
| 0 | `/model-info` before | | movie_dna `v20261207-104804-e7f2cd7` on revision `vibespace-api-00027-dej` |
| 1 | Drift simulator | `python -m monitoring.simulate_traffic --mode normal --n 200`, then `--mode skewed --n 200` | 400 `/predict` requests (SIMULATION), all 200. Normal from 11:47:05Z, skewed from 11:47:57Z |
| 2 | Monitor | [monitor run 47813810954](https://github.com/nikhilsk98/VibeSpace/actions/runs/47813810954) (`gh workflow run monitor.yml -f simulation=skewed -f since=2026-12-07T11:47:57Z`) | decision **drift**: PSI language_group 8.948, runtime 5.186, genre_mix 0.340 (threshold 0.2), and more. The recommender monitor returned `insufficient_data` (471 current / 393 baseline swipes), so recsys retraining was not started |
| 3 | Notification | issue [#73](https://github.com/nikhilsk98/VibeSpace/issues/73) "Retraining triggered: PSI language_group 8.948 > 0.2; …" | opened by the monitor |
| 4 | Retraining | [model-train run 47814420839](https://github.com/nikhilsk98/VibeSpace/actions/runs/47814420839), started by the monitor | trained on the DVC data (13,666 movies) |
| 5 | Validation gate | same run | **passed**: validation MAE 0.1548, 38.3% better than the baseline 0.2508 (≥ 15% required); R² 0.514 (≥ 0.30) |
| 6 | Bias gate | same run | **passed**: all 22 gated slices have MAE ≤ 1.25 × overall; worst slice primary_genre=romance at 1.135 |
| 7 | Champion rule | same run | **promoted** `v20261207-115523-e7f2cd7`. Validation MAE 0.15479 against the champion's 0.15479: not worse than the champion by more than 0.002. The data had not changed, so the retrained model is as good as the champion, not better |
| 8 | Redeploy | [deploy run 47816862450](https://github.com/nikhilsk98/VibeSpace/actions/runs/47816862450) | new revision `vibespace-api-00031-rix` with no traffic, smoke test passed, canary 10% → 50% → 100%: "healthy at every step", **promoted** |
| 9 | Notification | issue [#74](https://github.com/nikhilsk98/VibeSpace/issues/74) "New model deployed: v20261207-115523-e7f2cd7" | opened by the deploy |
| 10 | `/model-info` after | | movie_dna and catalog_dna `v20261207-115523-e7f2cd7`; two_tower and ranker unchanged; no fallbacks. Release checks after the deploy: 0 violations, spot-check 20/20 |

**Known gap, found by this run.** The deploy in step 8 was started with `gh workflow run deploy.yml`, not by its
`workflow_run` trigger. When the monitor starts `model-train.yml`, the run belongs to `github-actions[bot]`, and
GitHub does not start new workflow runs from events caused by the workflow token. So `deploy.yml` never heard that
model-train completed. A model-train run started by a push or by a person does trigger the deploy (loop 2 below,
and deploy run [47804432628](https://github.com/nikhilsk98/VibeSpace/actions/runs/47804432628) after the v2.1
merge). Suggested fix: when model-train promotes a new champion, it dispatches `deploy.yml` itself (workflow
dispatch is allowed with the workflow token), or the monitor dispatches with a GitHub App token.

**Fixed after this run.** `model-train.yml` and `recsys-train.yml` now start `deploy.yml` themselves after a
promotion on `main` (`Deployment/scripts/deploy_after_promote.py`; a new two-tower or ranker champion deploys with
`force`). `deploy.yml` no longer has a `workflow_run` trigger, so a promotion starts exactly one deploy.

## The gate that keeps the champion (2026-12-07)

| Step | Link | Result |
|---|---|---|
| Recsys retraining on the v2.1 merge | [recsys-train run 47803358453](https://github.com/nikhilsk98/VibeSpace/actions/runs/47803358453) | two-tower gate **passed** (recall@100 0.462, 1.95 × popularity); ranker gate **passed** (NDCG@10 0.173, 1.15 × two-tower, 1.05 required); bias gate **failed** |
| Notification | issue [#72](https://github.com/nikhilsk98/VibeSpace/issues/72) "Recsys training: FAILED: bias gate failed" | nothing promoted: production kept two-tower `v20261205-072351-da68598` and ranker `v20261205-181122-d85759e` |

## Earlier loops (v2.0, 2026-12-05)

| Step | Link | Result |
|---|---|---|
| Drift | issue [#42](https://github.com/nikhilsk98/VibeSpace/issues/42) "Retraining triggered: PSI language_group 8.522 > 0.2; …" | 2,691 requests; drifted feature share 1.00; prediction mean shift 0.300 |
| Recsys retraining | issue [#46](https://github.com/nikhilsk98/VibeSpace/issues/46) ([run 47550626838](https://github.com/nikhilsk98/VibeSpace/actions/runs/47550626838)) | two-tower **not promoted** (validation recall@100 0.4542, worse than the champion's 0.4593 by more than 0.005): the champion was kept. Ranker **promoted** `v20261205-181122-d85759e` |
| Redeploy | issue [#47](https://github.com/nikhilsk98/VibeSpace/issues/47) "New model deployed: v20261205-175732-d85759e" ([deploy run 47551229764](https://github.com/nikhilsk98/VibeSpace/actions/runs/47551229764)) | revision `vibespace-api-00014-zec` at 100% |

## How to reproduce

```bash
cd Deployment
URL=https://vibespace-api-jx7ktsdmqa-ue.a.run.app
.venv/bin/python -m monitoring.simulate_traffic --url $URL --mode normal --n 200
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
.venv/bin/python -m monitoring.simulate_traffic --url $URL --mode skewed --n 200
cd .. && gh workflow run monitor.yml --ref main -f simulation=skewed -f since="$START"
gh issue list --limit 3                     # "Retraining triggered: …"
gh run list --workflow model-train.yml --limit 1
gh workflow run deploy.yml --ref main       # if model-train promoted a new champion (see the known gap above)
```
