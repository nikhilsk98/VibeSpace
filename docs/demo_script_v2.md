# VibeSpace v2 demo script (about 11 minutes)

A walk-through for the final presentation. Each step lists what to show, what to say and a fallback if
something is not available on the day. Open the tabs before you start.

| Tab | URL / command |
|---|---|
| App | the Cloud Run URL (the API serves the app), or `make -C Deployment ui` → <http://localhost:8000> |
| API | <https://vibespace-api-jx7ktsdmqa-ue.a.run.app/docs> |
| Dashboard | Cloud Monitoring → Dashboards → "VibeSpace API" (project `vibespace-mlops`) |
| Actions | GitHub → Actions: `deploy`, `monitor`, `model-train` |
| Repo | the root `README.md` (architecture diagram) |

## 1. The problem (1 minute)

"Genres and 'because you watched' don't capture what you want to feel tonight. VibeSpace starts from a mood,
describes every movie with 12 Movie DNA scores and learns from each swipe in the same session."

Show the Mermaid diagram in the root README: data → models → registry → backend → frontend → monitoring loop.

## 2. Tonight's movie (3 minutes)

1. On the landing page press **Find my movie** (guest mode: nothing is stored until you sign in).
2. Mood check: pick up to three moods (**Cozy**, **Laughing**) and, optionally, **Add how you feel right now**
   (Stressed). Press **Start swiping**.
3. The deck: the top card's trailer plays muted from a good moment (cookieless YouTube embed; the poster stays
   when a trailer cannot play). Swipe with a drag, the buttons and the arrow keys (← pass, → like, ↑ super like),
   so keyboard access is visible too. Every card shows its match %, certification, cast and where it streams.
4. The match meter fills with each like (+4) and super like (+8). Open it and press **Reveal my match now**, or keep
   swiping until it reveals itself at 75%.
5. The match: the same % as on the card, a "why" line built from the moods and the liked movies, where to watch it
   and two runners-up. **Replay the reveal**, then **Keep swiping**.
6. Tap a card title for the details: a 30-second trailer preview, IMDb and TMDB ratings, cast, director, keywords
   and **More like this**.
7. **Sign in** (Google, or an email link) and the guest swipes move into the account once; **Matches** lists
   tonight's matches and the saved movies; **Profile** holds the streaming services, the theme, trailer sound
   and autoplay, **Show the tutorial again** and **Reset my taste**.

Fallback: `make -C Deployment ui-e2e` serves the same app on <http://localhost:8787> with test data and fake
trailers, so the demo works offline.

## 3. The API behind it (1 minute)

1. `/docs`: the `/api` layer the app uses (recommendations, match, details, saved, matches, swipes) next to the
   `/v2` contract (sessions, swipes, rooms). The TypeScript types are generated from the same `openapi.json`.
2. Group rooms stay available in `/v2/rooms` (fairness score: mean match − 0.5 · max(0, 0.5 − lowest member
   match)); the designed UI does not show them yet.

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
   retriever/ranker version, session length, room completions. The app's swipes are logged in the same
   monitoring contract, so they feed these panels too.
2. Alerts: 5xx rate, p95 latency, uptime, like-rate drop; all go to the team channel.
3. `monitor.yml`: drift (PSI + Evidently), Model 1 decay on newly labelled data, and recommender quality from
   swipes (like-rate vs the 7-day baseline, online NDCG@10). A threshold opens an issue and starts
   `model-train.yml` / `recsys-train.yml`; a new champion goes out through the same canary.

## 7. Close (30 seconds)

"Data, three models, a registry, a canary-deployed API, a React app and a monitoring loop that retrains
itself. All of it is reproducible from the READMEs."

## Before the demo

- [ ] `curl -s $API/health` answers `"status":"ok"`; warm the service with one `/recommend` call (cold start).
- [ ] One browser profile signed in (for Matches and Profile) and one private window for guest mode.
- [ ] Dashboard time range: last 7 days.
- [ ] A `deploy` run with the canary steps and the drill table are open in tabs.
