# VibeSpace web app

The phone-first web app of VibeSpace: pick a mood, swipe through movie trailers, get your movie match. It is built
to the approved design (`design/DESIGN_SPEC.md`, mockup `design/vibespace-flow.html`) and served by the API service
itself (FastAPI serves `frontend/dist` with a single-page fallback), so the app and the API share one URL.

|          |                                                                                                                                                                               |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Stack    | React 18, TypeScript (strict), Vite, Tailwind CSS (design tokens in `src/styles.css`), Framer Motion, React Router, TanStack Query, Zustand, Firebase Auth                    |
| API      | `/api` on the same origin; types generated from `Deployment/openapi.json` (`npm run gen:api` → `src/api/schema.d.ts`)                                                         |
| Guests   | stateless on the server: tonight's session lives in `localStorage` and travels with every request                                                                             |
| Sign-in  | Google or a passwordless email link (Firebase Auth); the web config comes from `GET /api/config` at start                                                                     |
| Trailers | the cookieless `youtube-nocookie.com` embed driven over its postMessage API (no YouTube script, no cookies); muted autoplay behind the top card, 30-second preview on details |

## Run it

```bash
# 1. dependencies (Node 24, see .nvmrc)
npm ci

# 2a. against the real local stack (Postgres + Redis + Auth emulator, see Deployment/README.md)
make -C ../Deployment dev-services migrate load-catalog
make -C ../Deployment ui            # builds this app and serves it with the API: http://localhost:8000

# 2b. or hot reload: run the API (make -C ../Deployment serve, port 8080) and
VIBESPACE_API_URL=http://127.0.0.1:8080 npm run dev     # http://localhost:5173 (proxies /api)

# 2c. no Docker at all: the API on in-memory fakes (240 fixture movies) + the Auth emulator
npm run emulators &                 # Firebase Auth emulator on :9099 (needs Java)
make -C ../Deployment ui-e2e        # http://localhost:8787
```

## Checks

```bash
npm run lint && npm run format:check && npm run typecheck
npm run test:coverage               # Vitest, thresholds in vite.config.ts
npm run build                       # production build + bundle size budget (scripts/check-bundle-size.mjs)
npx playwright install chromium && npm run e2e     # starts the emulator and the E2E server itself
E2E_BASE_URL=https://<staging-url> npm run e2e     # the same specs against a deployed environment
#   (signed-in specs there need an Auth emulator on the same host: E2E_EMULATOR=1; each run uses its own accounts)
npm run lighthouse                  # performance + accessibility of the deck (targets >= 90)
node scripts/screens.mjs --base http://127.0.0.1:8787 --out /tmp/screens    # phone + laptop screenshots
```

## Layout

| Path              | What                                                                                                                                                                   |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/pages/`      | Landing, Mood, Swipe, Details, Match, Matches, Profile, AuthFinish, NotFound (one lazy chunk each)                                                                     |
| `src/components/` | layout (tabs / top nav), sheets, the card, the deck, the trailer player, rings, icons                                                                                  |
| `src/store/`      | `session` (tonight, persisted), `settings` (theme, trailers, services, persisted), `auth`, `ui`                                                                        |
| `src/api/`        | typed client and generated types                                                                                                                                       |
| `src/lib/`        | moods, formatting, cookieless YouTube player, sign-in (Firebase is lazy-loaded in its own chunk)                                                                       |
| `tests/unit/`     | Vitest + Testing Library                                                                                                                                               |
| `tests/e2e/`      | Playwright, phone 390×844 and laptop 1440×900: guest and signed-in flows, 30-card trailer run, and a sweep of every screen (console, network, layout, axe WCAG 2.1 AA) |

CI: `.github/workflows/frontend-ci.yml` (lint, types, contract types, unit tests with coverage, build with the size
budget, Playwright on the local stack). Deployment: the serving image builds this app (`Deployment/Dockerfile`,
stage `frontend`) and `deploy.yml` rolls it out with the API.
