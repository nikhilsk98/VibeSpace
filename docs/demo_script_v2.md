# VibeSpace v2 demo script (about 12 minutes)

A walk-through for the final presentation. Each step lists what to show, what to say and a fallback if
something is not available on the day. Open the tabs before you start.

| Tab | URL / command |
|---|---|
| App | the Firebase Hosting URL (`vibespace-app`), or `cd Frontend && npm run mock-api`, `npm run emulators`, `npm run dev` → <http://localhost:5173> |
| API | <https://vibespace-api-jx7ktsdmqa-ue.a.run.app/docs> |
| Dashboard | Cloud Monitoring → Dashboards → "VibeSpace API" (project `vibespace-mlops`) |
| Actions | GitHub → Actions: `deploy`, `monitor`, `model-train` |
| Repo | the root `README.md` (architecture diagram) |

## 1. The problem (1 minute)

"Genres and 'because you watched' don't capture what you want to feel tonight. VibeSpace starts from a mood,
describes every movie with 12 Movie DNA scores and learns from each swipe in the same session."

Show the Mermaid diagram in the root README: data → models → registry → backend → frontend → monitoring loop.

## 2. Solo session (3 minutes)

1. Sign in with Google (emulator: "Add new account").
2. Under "What do you want to feel?" pick **Cozy**; optionally set "How do you feel right now?" (stressed), a
   language and a maximum runtime.
3. Swipe five cards. Use a drag, the buttons and the arrow keys (← skip, → like, ↑ love), so keyboard access
   is visible too.
4. Point out that the next cards change: the session vector moves towards liked movies (+0.3, love +0.5) and
   away from skipped ones (−0.15), and the deck is re-ranked with MMR for variety.
5. Open **Profile**: the taste radar (12 DNA dimensions) and the liked movies.

Fallback: the mock API uses the same formulas, so the demo works offline.

## 3. Group room (2 minutes)

1. **Rooms → Create room**, press **Copy link** and open it in a private window as a second user (or type the
   room code under **Join**).
2. Both users swipe; the results section on the room page fills in (it refreshes every 3 seconds). The
   ranking uses the fairness score: mean match − 0.5 · max(0, 0.5 − lowest member match), so nobody gets a
   movie they would hate.

## 4. Models and the API (2 minutes)

1. `GET /model-info`: the Movie DNA champion version, and the `recsys` block with the active retriever and
   ranker, their versions and any fallback (`RETRIEVER=two_tower|dna`, `RANKER=lightgbm|score`).
2. `POST /predict` with a plot (show the 12 scores), `POST /recommend` with a mood (show the "why" lines).
3. One sentence per model: Movie DNA (an MLP on plot embeddings, trained on Tag Genome labels), two-tower retrieval, LightGBM ranker.
   The only pretrained model is `all-MiniLM-L6-v2`.

## 5. Safe releases: canary and rollback (2 minutes)

1. Open a `deploy` run: tests → build → no-traffic revision → smoke test → canary 10% → 50% → 100%.
2. Show the canary drill table in `Deployment/README.md`. A faulty TEST revision passed the smoke test and
   was caught at 10% (19% 5xx). Traffic went back to the stable revision automatically, and the issue
   "Canary rolled back: ..." was produced.

## 6. Monitoring loop (2 minutes)

1. Dashboard: requests, p95 latency, 5xx; then the new panels: swipes per mood, like-rate per mood and per
   retriever/ranker version, session length, room completions.
2. Alerts: 5xx rate, p95 latency, uptime, like-rate drop; all go to the team channel.
3. `monitor.yml`: drift (PSI + Evidently), Model 1 decay on newly labelled data, and recommender quality from
   swipes (like-rate vs the 7-day baseline, online NDCG@10). A threshold opens an issue and starts
   `model-train.yml` / `recsys-train.yml`; a new champion goes out through the same canary.

## 7. Close (30 seconds)

"Data, three models, a registry, a canary-deployed API, a React app and a monitoring loop that retrains
itself. All of it is reproducible from the READMEs."

## Before the demo

- [ ] `curl -s $API/health` answers `"status":"ok"`; warm the service with one `/recommend` call (cold start).
- [ ] Two browser profiles signed in for the room demo.
- [ ] Dashboard time range: last 7 days.
- [ ] A `deploy` run with the canary steps and the drill table are open in tabs.
