# VibeSpace Frontend

The VibeSpace web app: pick a mood, swipe through movie cards, watch your taste profile (Movie DNA radar) change,
and swipe together with friends in a room. It talks only to the VibeSpace API (`/v2` endpoints, contract C4)
with a Firebase ID token.

| | |
|---|---|
| Stack | Vite 8, React 18, TypeScript 5 (strict), Tailwind CSS 4, TanStack Query 5, Zustand 5, React Router 6, Framer Motion |
| Auth | Firebase Authentication (Google sign-in); the Auth emulator for local runs and E2E tests |
| API types | generated from the OpenAPI contract with `openapi-typescript` (`src/api/schema.d.ts`) |
| Tests | Vitest + Testing Library (unit, coverage >= 85%), Playwright (E2E, desktop and mobile), Lighthouse |
| Hosting | Firebase Hosting site `vibespace-app` (preview channel per pull request, live on `main`) |

## Quick start (no cloud account needed)

Requirements: Node 24 (`.nvmrc`) and Java 11+ (for the Firebase Auth emulator).

```bash
cd Frontend
npm ci
cp .env.example .env.local          # local values: mock API + Auth emulator (no secrets)

npm run mock-api                    # terminal 1: mock /v2 API on http://localhost:8787 (synthetic catalog)
npm run emulators                   # terminal 2: Firebase Auth emulator on 127.0.0.1:9099
npm run dev                         # terminal 3: app on http://localhost:5173
```

Sign in with the emulator's "Add new account" button. The mock API keeps state in memory and uses the same
formulas as the backend (session update like +0.3 / love +0.5 / skip -0.15, MMR lambda 0.7, room fairness), so
the deck reacts to swipes the way production does.

## Configuration

All settings are Vite environment variables (`.env.example` lists them). None of them is secret: Firebase web
config is public by design; access is controlled by Firebase Auth and the API.

| variable | meaning |
|---|---|
| `VITE_API_BASE_URL` | VibeSpace API base URL (mock: `http://localhost:8787`) |
| `VITE_FIREBASE_API_KEY`, `VITE_FIREBASE_AUTH_DOMAIN`, `VITE_FIREBASE_PROJECT_ID`, `VITE_FIREBASE_APP_ID` | Firebase web app config |
| `VITE_FIREBASE_AUTH_EMULATOR_HOST` | set to `127.0.0.1:9099` to use the Auth emulator (leave empty in production) |

`.env.e2e` holds the fixed values used by the E2E build (`npm run build:e2e`).

## Scripts

| command | what it does |
|---|---|
| `npm run lint` / `npm run format:check` / `npm run typecheck` | ESLint (strict, a11y, hooks; zero warnings), Prettier, `tsc` |
| `npm test` / `npm run test:coverage` | Vitest unit tests (coverage gate: lines/functions/statements 85%, branches 80%) |
| `npm run e2e` | Playwright: starts the mock API, the Auth emulator and the E2E build, runs desktop + Pixel 7 |
| `npm run lighthouse` | Lighthouse (mobile) on the swipe deck; fails below 0.90 performance or accessibility |
| `npm run build` | type check, production build, bundle-size budget (`scripts/check-bundle-size.mjs`) |
| `npm run gen:api` | regenerate `src/api/schema.d.ts` from the API contract (see below) |

E2E against a deployed site: `E2E_BASE_URL=https://<site> npx playwright test` (the local servers are not
started then).

## API contract

The client follows API v2 exactly as the backend publishes it: `Deployment/openapi.json` (contract C4, exported
from the FastAPI app by `Deployment/scripts/export_openapi.py`). `npm run gen:api` copies it and regenerates
`src/api/schema.d.ts`; `src/api/types.ts` gives the generated types short names. CI regenerates the types and
fails when `src/api/schema.d.ts` is out of date, and it also runs when `Deployment/openapi.json` changes.

The mock API (`mock-api/`) follows the same contract: paths, status codes (`201` on create, `204` on delete),
response shapes and the error body `{"error": {"code", "message"}}`. Its moods come from the serving API's mood
mapping:

```bash
Deployment/.venv/bin/python Frontend/mock-api/build_moods.py   # rewrites mock-api/moods.json
```

Rooms are addressed by their 6-character code. There is no read-only room endpoint: the room page joins
(`POST /v2/rooms/{code}/join` is idempotent) to get the member's cards, and polls
`GET /v2/rooms/{code}/results` every 3 seconds for members and results.

## Layout

```
src/
  api/          typed client (Bearer token, X-Request-ID, error parsing) and generated schema
  components/   SwipeDeck (drag, keyboard, buttons, live region), MovieCard, TasteRadar, Layout, states
  pages/        sign-in, mood, deck, profile, rooms, room, join, settings (delete my data), 404
  store/        Zustand stores: auth, theme (persisted), deck queue
  hooks/        TanStack Query hooks (rooms poll every 3 s)
  lib/          auth service (lazy Firebase), swipe gestures, radar geometry, DNA labels
mock-api/       dependency-free Node mock of the /v2 API
tests/unit/     Vitest; tests/e2e/ Playwright
```

## Accessibility and performance

- Every swipe works with buttons and the keyboard (arrow keys: left skip, right like, up love); the
  result is announced in a live region. Colours meet WCAG AA in light and dark themes.
- Routes and Firebase are lazy-loaded; budgets: initial JS <= 260 kB gzip, any chunk <= 200 kB, CSS <= 30 kB.

## Deployment

`.github/workflows/frontend-ci.yml` runs lint, types, unit tests, the build and the E2E tests on every change in
`Frontend/`. `.github/workflows/frontend-deploy.yml` deploys a preview channel (`pr-<number>`, 7 days) for pull
requests and the live site on `main`, using Workload Identity. It runs only when the repository variable
`FIREBASE_HOSTING_ENABLED` is `true` (set it once the Firebase project and the `vibespace-app` site exist).

Manual deploy (needs `firebase login`):

```bash
npm run build && npx firebase deploy --only hosting:vibespace-app --project vibespace-mlops
```
