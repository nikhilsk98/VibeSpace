# VibeSpace presentation numbers

The numbers for the slides and the demo, with where each one comes from. The **v2.0 (live)** column is
production today (revision `vibespace-api-00022-key`, `main` `404246b`), read from `GET /api/health`,
`GET /model-info`, the model READMEs and the release report on 2026-12-06. The **v2.1** column is filled in after the four
v2.1 parts are merged into `v21-integration` and released through the canary. Until then it says *after
integration*.

## Catalog and trailers

| Number | v2.0 (live) | v2.1 | Source |
|---|---|---|---|
| Movies in the served catalog | 61,404 | after integration | `/api/health` `catalog_size` |
| Movies eligible for the deck | 60,716 | after integration | `/api/health` `deck_movies` |
| Movies with a playable trailer | 28,776 (47.4% of the deck) | after integration (Part A trailer coverage) | `/api/health` `playable_trailers` |
| Movie DNA training catalog | 13,666 movies, 12 feelings | unchanged (genome-stage inputs are frozen) | `/model-info` `catalog_size`, `Data-Pipeline/README.md` |
| Mood mapping | v1 (UI mapping v1.1) | v1 (mapping v2 is deferred) | `/model-info` `mood_mapping_version`, `/api/health` `mood_mapping` |
| IMDb ratings | on (OMDb) | after integration (Part A daily fill) | `/api/health` `imdb_ratings` |

## Models

| Model | Metric | v2.0 (live) | v2.1 | Source |
|---|---|---|---|---|
| Model 1, Movie DNA (`v20261205-175732-d85759e`) | test MAE / RMSE | 0.156 / 0.202 | after integration (Part B) | `/model-info` `metrics.test` |
| | test R² / Spearman | 0.503 / 0.709 | after integration | `/model-info` `metrics.test` |
| | validation MAE / Spearman | 0.155 / 0.716 | after integration | `/model-info` `metrics.val` |
| Model 2, two-tower retrieval (`v20261205-072351-da68598`) | Recall@100 val / test | 0.462 / 0.416 | after integration | `Recsys-Pipeline/README.md` |
| | Recall@50 val / test | 0.327 / 0.290 | after integration | same |
| | gate: Recall@100 vs popularity | 1.95× (needs ≥ 1.2×) | after integration | same |
| | Coverage@100 val / test | 0.661 / 0.680 | after integration | same |
| Model 3, LightGBM LambdaRank ranker (`v20261205-181122-d85759e`) | NDCG@10 val / test | 0.172 / 0.168 | after integration (Part B: app-like mood targets + keyword feature) | `Recsys-Pipeline/README.md` |
| | gate: NDCG@10 vs two-tower order | 1.115× (needs ≥ 1.05×) | after integration | same |
| Serving | retriever / ranker | two-tower + DNA kNN / LightGBM, no fallbacks | after integration | `/model-info` `recsys` |

## Releases (canary)

Each step lasts 10 minutes. It is judged on the probes and on Cloud Monitoring (5xx share and p95, compared with the stable revision). A breach rolls back automatically.

| Rollout | Step | Probes (requests / 5xx / p95) | Cloud Monitoring, candidate | Result |
|---|---|---|---|---|
| v2.0 rollout 2, `00018-tug` (PR #49) | 10% / 50% / 100% | 345 / 0 / 140 ms · 348 / 0 / 138 ms · 3 / 0 / 106 ms | 303–311 req, 0 5xx, p95 50 ms | promoted |
| v2.0 final, `00022-key` (PR #55, `main` `404246b`) | 10% / 50% / 100% | 336 / 0 / 187 ms · 336 / 0 / 188 ms · 3 / 0 / 185 ms | 299–300 req, 0 5xx, p95 60 ms | promoted |
| v2.1 release | 10% / 50% / 100% | after integration | after integration | after integration |

## Quality: bugs and tests

| Number | v2.0 | v2.1 | Source |
|---|---|---|---|
| Bugs found and fixed during build and release, each with a regression test | 44 (B01–B44) | after integration | release bug log |
| Data-Pipeline tests | 301 passed | after integration | `pytest` in `Data-Pipeline/` |
| Model-Pipeline tests | 260 passed | after integration | `pytest` in `Model-Pipeline/` |
| Recsys-Pipeline tests | 94 passed | after integration | `pytest` in `Recsys-Pipeline/` |
| Deployment tests (unit, contract, integration) | 431 passed, 1 skipped | 432 passed, 1 skipped so far (Part D) | `pytest` in `Deployment/` with `VIBESPACE_INTEGRATION=1` |
| Frontend unit tests (Vitest) | 119 | 129 so far (Part D) | `npm run test:coverage` |
| Playwright E2E, phone + laptop (local stack) | 32 | 34 so far (Part D adds the seen-it regression) | `npx playwright test` |
| schemathesis (full OpenAPI, local) | 3,688 cases, 0 failures | after integration | release report |
| Lighthouse, deck page (mobile) | 100 / 100 / 96 (performance / accessibility / best practices) | after integration | release report |
| Initial JS bundle (gzip) | 68 kB (budget 260 kB) | 68 kB so far | `npm run build` |
