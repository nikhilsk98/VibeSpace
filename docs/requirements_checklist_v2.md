# VibeSpace v2 (Phase 4 Part 5): requirements checklist

Each requirement of Part 5 (frontend, production wiring, canary, monitoring, verification, docs) is mapped to
the files that implement it and the evidence that it works. Evidence was recorded on 2026-12-04. The checklists
of the earlier phases are in `Data-Pipeline/docs/`, `Model-Pipeline/docs/` and `Deployment/docs/`.

## 5.1 React frontend

| Requirement | Implementation | Evidence |
|---|---|---|
| Vite + React + TypeScript (strict), Tailwind, TanStack Query, Zustand, React Router, Framer Motion | `Frontend/` (`package.json`, `tsconfig.json`, `vite.config.ts`) | `npm run typecheck`, `npm run lint` (0 warnings) |
| Firebase Auth (Google), Bearer ID token on every API call | `Frontend/src/lib/auth.ts`, `src/api/client.ts` | unit tests `tests/unit/auth.test.ts`, `client.test.ts`; E2E sign-in through the Auth emulator |
| Typed API client generated from the OpenAPI contract (C4) | `Deployment/openapi.json` (Part 4) → `npm run gen:api` → `src/api/schema.d.ts`; mock API with the same shapes | CI regenerates the types and fails on a diff; it also runs when `Deployment/openapi.json` changes |
| Mood picker, swipe deck (drag, buttons, keyboard), taste radar, likes, rooms, results, delete my data | `Frontend/src/pages/`, `src/components/` | Vitest 60 tests, lines 98%, branches 90%; Playwright 8 tests (desktop + Pixel 7): 5 swipes change the deck, likes appear in the profile, a two-user room shows results, delete my data |
| Accessibility and performance | keyboard swipes, live region, WCAG AA colours, lazy routes, bundle budgets | Lighthouse (mobile, swipe deck): performance 0.94–0.95, accessibility 1.00, best practices 1.00; initial JS 126.9 kB gzip (budget 260 kB) |
| CI and hosting | `.github/workflows/frontend-ci.yml`, `frontend-deploy.yml` (preview channel per PR, live on `main`, Workload Identity) | actionlint and `act` runs pass; hosting waits for the Firebase site (`FIREBASE_HOSTING_ENABLED`) |

## 5.2 Production wiring

| Requirement | Implementation | Evidence |
|---|---|---|
| Image build pulls the champions (Movie DNA, catalog DNA, two-tower, ranker) and records their versions | `Deployment/scripts/pull_recsys.py`, `deploy/deploy.sh` step 2, `deploy/stage_context.sh`, `Dockerfile` | `tests/test_recsys_wiring.py` (local registry: pull, checksum failures, missing pointers); against the real registry all three C2/C3 champions are still missing and are recorded as `missing` |
| `RETRIEVER=two_tower`, `RANKER=lightgbm` in production with automatic fallback; versions in `/model-info` and `/v2/health` | `deploy/deploy.sh` (flags), `Dockerfile` (installs `vibespace_recsys`, sets `TWO_TOWER_BUNDLE_DIR` / `RANKER_BUNDLE_DIR`), `app/recsys_wiring.py`, Part 4's `app/v2/service.py` `build_plugins` | `test_flag_resolution`, `test_model_info_reports_recsys` |
| Full catalog in Cloud SQL | Part 4's `Deployment/scripts/load_catalog.py` (tables `movies` + `catalog_versions`, pgvector, HNSW, content-hashed, idempotent) | run by `deploy/deploy_staging.sh`; tests in `tests/v2/test_load_catalog.py` |

## 5.3 Canary rollout

| Requirement | Implementation | Evidence |
|---|---|---|
| No-traffic revision with the tag `candidate` → smoke test → 10% → watch 10 min → 50% → watch → 100% | `Deployment/deploy/canary.py`, `configs/canary.yaml`, `deploy/deploy.sh` step 8, `.github/workflows/deploy.yml` | `tests/test_canary.py` (21 tests, 98% coverage) |
| 5xx rate and p95 latency from Cloud Monitoring vs the stable revision | `CloudMonitoringMetrics` (per-revision `request_count`, `request_latencies` p95) + probes of the candidate URL | `test_monitoring_signal_rolls_back_when_probes_are_fine`, `test_cloud_monitoring_parses_time_series` |
| Automatic rollback and the GitHub issue "Canary rolled back" | `canary.py` (exit 3), `helpers.py` status `canary_rolled_back`, `monitoring/notify.py` | issue text "Canary rolled back: 10% step: probes: 5xx rate 19.0% > 5% (4/21)" |
| Proven with a deliberately bad TEST revision | drill-only fault switch `VIBESPACE_FAULT_RATE` / `VIBESPACE_FAULT_AFTER_REQUESTS` | revision `vibespace-api-00010-zay` passed the smoke test, was rolled back at 10%; production stayed on `vibespace-api-00008-nak` (Deployment/README.md, Canary rollout) |

## 5.4 Monitoring for the new parts

| Requirement | Implementation | Evidence |
|---|---|---|
| Log-based metrics: swipes and like-rate per mood and per retriever/ranker version, session length, room completions | `Deployment/deploy/monitoring/metrics/*.json`, event contract `app/events.py` | 4 metrics created in `vibespace-mlops`; `tests/test_events.py`, `test_like_rate_alert_and_metrics_templates` |
| Dashboard panels | `deploy/monitoring/dashboard.json` (6 new panels) | dashboard "VibeSpace API" updated |
| Alert when like-rate drops > 30% vs the baseline | `deploy/monitoring/alert_like_rate.json` (1 h vs previous 24 h, the longest lookback Cloud Monitoring allows on log-based metrics) + the daily 7-day-baseline rule in `monitor.yml` | policy "vibespace-api: like-rate down more than 30% vs baseline" created |
| `monitor.yml`: recsys drift and delayed-label quality → `recsys-train.yml` / `model-train.yml` | `Deployment/monitoring/recsys_quality.py`, `configs/recsys_monitoring.yaml`, job `recsys` | `tests/test_recsys_quality.py`; `act`: decision `quality_drop` ("like-rate 0.210 < 0.70 x baseline 0.450"), dispatch printed |
| Alerts to a team address; no personal email in the README (F17) | `deploy/setup_monitoring.sh` (`--email` team address or `--channel`; no default) | `git grep` finds no personal address |

## 5.5 Load and end-to-end verification

| Requirement | Implementation | Evidence |
|---|---|---|
| Locust against production, 50 users, 10 minutes | `Deployment/loadtest/locustfile.py`, `loadtest/check_results.py` | 2026-12-04, `vibespace-api` (revision `vibespace-api-00008-nak`), 50 users, 10 min: 10,085 requests, 0 failures, 16.8 req/s, p50 49 ms, p95 86 ms (`/recommend` p95 66 ms, `/predict` p95 100 ms): PASS (failure ratio <= 1%, p95 <= 3 s) |
| Playwright E2E against the real backend | `Frontend/tests/e2e/` with `E2E_BASE_URL` | 8 passed (desktop + Pixel 7) against Part 4's local stack (`docker-compose.dev.yml`: API v2, Postgres + pgvector with 13,666 movies, Redis, Auth emulator); production waits for the Firebase site and the production v2 wiring |
| Cost check | read-only inventory of running resources | see the Part 5 report |

## 5.6 Docs

| Requirement | Where |
|---|---|
| Root README v2 with the Mermaid architecture diagram | `README.md`, section "VibeSpace v2: What Is Built" |
| Frontend README | `Frontend/README.md` |
| Deployment README (canary, production wiring, flags, monitoring, load test) | `Deployment/README.md` |
| Demo script | `docs/demo_script_v2.md` |
| Handoff notes (no secrets) | `docs/context.md` |
