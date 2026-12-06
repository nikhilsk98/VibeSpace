# VibeSpace UI: API plan

This plan covers the API that the designed UI (`design/DESIGN_SPEC.md`, `design/vibespace-flow.html`) needs, where each
field comes from, what is missing today and how Phase 4 Part 5b adds it. The UI is served by the same FastAPI service
as the API (one URL). The new public layer lives under `/api`; `/v2` and the v1 endpoints keep working unchanged.

## 1. Principles

- **Guests are stateless.** The browser keeps tonight's session (moods, feeling, services, swipes, seen answers) in
  `localStorage` and sends it with every request as a `SessionState`. The server rebuilds the session vector from it
  (replay), so guests need no database row, cookie or Redis key.
- **Signed-in users are persisted.** A valid Firebase ID token (`Authorization: Bearer ...`) on any `/api` route makes
  the caller signed in. Their settings, saved movies, past matches, seen answers and swipes are stored in Postgres, and
  their long-term profile is blended into the recommendations.
- **One scoring function.** The card, the details page, the match screen and Matches all call the same function with
  the same `SessionState`, so a movie always shows the same match %, vibe tags and "why" for the same session.
- **No LLMs.** Every sentence comes from templates.
- **One error model** (shared with `/v2`): `{"error": {"code": "...", "message": "..."}}` with the HTTP status.
  Codes: `invalid_request` (422), `unauthenticated` (401), `not_found` (404), `rate_limited` (429),
  `unavailable` (503), `internal` (500).
- **Rate limits.** Guests by client IP, signed-in users by user id (slowapi with the Redis backend, as `/v2`).
- **Caching.** Hot reads (`/api/moods`, `/api/providers`, `/api/landing/posters`) send `Cache-Control: public,
  max-age=3600`; movie details and provider lists are cached in memory (LRU) on top of the Postgres cache tables.
- **Images** come from the TMDB image CDN: posters `w342` (cards) / `w500` (details), backdrops `w780`, cast photos
  `w185`, provider logos `w92`.

## 2. Endpoints and shapes

TypeScript types are what the frontend sees (generated from the OpenAPI document into `frontend/src/api/schema.d.ts`).
The Pydantic models live in `Deployment/app/api/schemas.py`.

### 2.1 Shared types

```ts
type MoodId = "hyped" | "cozy" | "inspired" | "scared" | "laughing" | "mind_blown" | "in_love" | "thoughtful";
type FeelingId = "drained" | "stressed" | "bored" | "restless" | "heartbroken" | "fine_actually";

type Provider = {
  id: number;            // canonical service id (configs/providers_us.yaml)
  name: string;          // "Prime Video"
  short_name: string;    // "Prime"
  logo_url: string;      // TMDB w92 logo
  is_user_service: boolean;
};
type Providers = { stream: Provider[]; rent: Provider[]; buy: Provider[]; attribution: "JustWatch" };
type Trailer = { youtube_key: string; start_seconds: number; playable: true } | null;
type CastMember = { name: string; photo_url: string | null };

type Card = {
  id: number;                 // catalog movie id (MovieLens movieId, contract C1)
  slug: string;               // "rocky-1976"
  title: string;
  year: number | null;
  runtime: number | null;     // minutes
  genres: string[];
  certification: string | null;   // US, e.g. "PG"
  intro: string;              // first sentence of the overview, at most 160 characters
  poster_url: string | null;
  backdrop_url: string | null;
  trailer: Trailer;
  match_percent: number;      // 0-100, calibrated (section 4.7)
  vibe_tags: string[];        // 2-3 plain words
  cast: CastMember[];         // top 4; the UI shows initials when photo_url is null
  providers: Providers;
  availability_summary: string;   // "Netflix ✓" | "Prime Video ✓ and Max" | "rent only" | "not streaming"
};

type SeenAnswer = { id: number; rating: "loved" | "not_for_me" | null };
type SessionState = {
  moods: MoodId[];            // 1-3, no duplicates
  feeling?: FeelingId;
  services: number[];         // canonical provider ids
  liked: number[];
  superliked: number[];
  passed: number[];
  seen: SeenAnswer[];
  seed_movie_id?: number;     // "Swipe more like [title]"
};

type Why = {
  text: string;               // one template sentence
  related_titles: { id: number; title: string }[];  // liked/super-liked movies most like this one
  tags: string[];
  basis: "Based on your mood and swipes" | "Based on your mood";
};

type MovieDetails = Card & {
  overview: string;
  director: string | null;
  writers: string[];
  release_date: string | null;    // US release date, ISO
  language: string;               // "English"
  cast_full: { name: string; character: string | null; photo_url: string | null }[];   // at most 10
  ratings: { match_percent: number; imdb: number | null; tmdb: number | null };
  why: Why;
  keywords: string[];
  facts: { certification: string | null; language: string; runtime_text: string | null; release_year: number | null };
  more_like_this: Card[];         // 4
};

type ApiError = { error: { code: string; message: string } };
```

Limits on `SessionState`: each id list has at most 1,000 entries, ids are positive integers, `services` has at most
40 entries. Unknown movie ids in the lists are ignored (they cannot move the session vector); unknown moods,
feelings or provider ids are a 422.

### 2.2 Public endpoints (guests and signed-in users)

| Method and path | Body | Response |
|---|---|---|
| `POST /api/recommendations` | `SessionState & { count?: number }` (1-30, default 10) | `{ cards: Card[]; meter: Meter }` |
| `POST /api/match` | `SessionState` | `{ movie: Card; match_percent; why: Why; availability_text; runners_up: Card[] (3); meter_percent }` |
| `POST /api/movies/{id_or_slug}` | `SessionState` (optional; empty = mood-free) | `MovieDetails` |
| `POST /api/movies/{id_or_slug}/similar` | `SessionState` | `{ cards: Card[] }` |
| `GET /api/moods` | | `{ moods: {id, label}[]; feelings: {id, label}[] }` |
| `GET /api/providers?region=US` | | `{ providers: {id, name, short_name, logo_url}[]; attribution: "JustWatch" }` (popular first) |
| `GET /api/landing/posters` | | `{ posters: string[] }` (about 45 URLs) |
| `POST /api/share` | `{ movie_id; moods: MoodId[]; match_percent }` | `{ url }` (`/s/{token}`) |
| `GET /s/{token}` | | small HTML page with Open Graph tags ("It's a 92% movie match: Rocky (1976)", poster) |
| `GET /api/health` | | `{ status; catalog_size; details_coverage; trailer_coverage; version; ... }` |
| `GET /api/attribution` | | `{ tmdb: string; justwatch: string }` |

```ts
type Meter = { percent: number; ready: boolean; lead: number };   // likes x4 + super likes x8 (cap 100); ready at 75
```

`POST` is used for the movie details on purpose: the session travels with the request, so the match % and the "why"
equal the card that was tapped. `{id_or_slug}` accepts `1234` or `rocky-1976`.

### 2.3 Signed-in endpoints (401 for guests; guests keep these in `localStorage`)

| Method and path | Body | Response |
|---|---|---|
| `GET /api/me` | | `Me` |
| `PUT /api/me` | `Partial<Me>` without `email` | `Me` |
| `DELETE /api/me` | | 204, deletes the user and all their data |
| `GET /api/saved` | | `{ items: SavedItem[] }` |
| `POST /api/saved` | `{ movie_id; source?: "manual" }` | `SavedItem` (201) |
| `DELETE /api/saved/{movie_id}` | | 204 |
| `GET /api/history` | | `{ items: MatchRecord[] }` (past matches, newest first) |
| `POST /api/matches` | `{ movie_id; moods; feeling?; match_percent }` | `MatchRecord` (201): records an accepted match |
| `POST /api/swipes` | `{ swipes: {movie_id, action: "like" \| "superlike" \| "pass"}[]; moods; feeling?; match? }` | `{ stored: number }` |
| `DELETE /api/swipes/tonight` | | 204 (clear tonight's swipes) |
| `POST /api/seen` | `{ movie_id; rating: "loved" \| "not_for_me" \| null }` | 204 |
| `DELETE /api/me/taste` | | 204 (reset the long-term profile and seen answers) |

```ts
type Me = { display_name: string | null; email: string | null; photo_url: string | null; services: number[];
            theme: "dark" | "light"; trailer_autoplay: boolean; trailer_sound: boolean };
type SavedItem = { movie: Card; source: "manual" | "superlike"; saved_at: string };
type MatchRecord = { id: string; matched_at: string; moods: MoodId[]; feeling: FeelingId | null; movie: Card;
                     match_percent: number };
```

`POST /api/swipes` also performs the one-time guest → signed-in sync: on the first sign-in the client posts tonight's
swipes (and the accepted match, if any) once; the server stores them, adds super likes to Saved
(`source = "superlike"`) and updates the long-term profile.

### 2.4 Pydantic models (summary)

`Deployment/app/api/schemas.py` defines `SessionState`, `RecommendationsRequest`, `CardOut`, `ProvidersOut`,
`ProviderOut`, `TrailerOut`, `CastOut`, `WhyOut`, `MeterOut`, `RecommendationsOut`, `MatchOut`, `MovieDetailsOut`,
`SimilarOut`, `MoodsOut`, `ProvidersListOut`, `PostersOut`, `ShareIn`, `ShareOut`, `MeOut`, `MeIn`, `SavedIn`,
`SavedOut`, `SavedListOut`, `MatchIn`, `MatchRecordOut`, `HistoryOut`, `SwipeBatchIn`, `SwipeBatchOut`, `SeenIn`
and `ApiHealthOut`. They mirror the TypeScript types above one to one (`extra="forbid"` on every request model,
`Literal` types for moods, feelings, actions and ratings, length limits as in 2.1). The committed
`Deployment/openapi.json` is generated from them, and CI fails when it drifts.

## 3. Where each field comes from

"Today" is `phase4-integration` before this PR. "Missing" fields are added by this PR as noted.

| Field | Today | Added by this PR |
|---|---|---|
| `id`, `title`, `year`, `runtime`, `genres` | `movies` table (Part 4 loader, from `movies_catalog.parquet`) | |
| `slug` | missing | computed: `title` + year, lowercase ASCII, hyphens |
| `certification` | missing | enrichment: TMDB `release_dates`, US certification |
| `intro` | missing (only the full overview, in the data pipeline) | enrichment: first sentence or 160 characters of the overview |
| `overview` | not in the `movies` table | enrichment |
| `poster_url` | `movies.poster_path` | enrichment refreshes it (`w342` / `w500`) |
| `backdrop_url` | missing | enrichment: `backdrop_path` (`w780`) |
| `trailer` | `movies.trailer_key` (first YouTube video; not checked) | enrichment: trailer selection (section 4.3) + YouTube oEmbed embeddability check, cached 30 days |
| `match_percent` | `/v2` has `match_score` (0-1, uncalibrated) | calibrated mapping (section 4.7) |
| `vibe_tags` | missing (`/v2` "why" has dimension names) | lookup from the top DNA dimensions (section 4.8) |
| `cast`, `cast_full`, `director`, `writers` | missing | enrichment: TMDB `credits` (top 10 cast with character and photo) |
| `providers`, `availability_summary` | missing | enrichment: TMDB `watch/providers` (US), canonicalised (section 4.6), refreshed daily |
| `release_date`, `language`, `keywords` | `language` code only | enrichment: US release date, language name, keywords |
| `ratings.imdb` | missing | OMDb by IMDb id (batch for the most popular titles, lazy fill for the rest) |
| `ratings.tmdb` | `movies.vote_average` | |
| `why` | `/v2` returns the top-3 dimensions | template sentence with shared vibes, shared keywords and related liked titles |
| `more_like_this` | missing | DNA neighbours of the movie, scored with the same session |
| `meter` | missing | likes x4 + super likes x8 |
| Moods `hyped` ... `thoughtful` | v1 has 10 target moods with other ids | `configs/mood_mapping_ui.yaml` (section 4.1) |
| Feelings | v1 has 6 current moods with other ids | caps and floors in the same file (section 4.2) |
| User settings, saved, matches, seen | missing | Alembic migration `0002` (section 5) |
| Share pages | missing | signed share tokens (no database row) |

## 4. Recommendation logic (shared with `/v2`)

The `/api` layer builds a `Query` and calls the existing `RecommendationPipeline` (two-tower + pgvector DNA
candidates → hard filters → LightGBM ranker or the score fallback → MMR). Nothing is copied.

1. **Mood mapping v1.1** (`configs/mood_mapping_ui.yaml`). Six UI moods reuse the v1 targets (hyped → beast_mode,
   cozy → cozy, inspired → inspire_me, laughing → laugh_out_loud, mind_blown → mind_bending, in_love → romantic).
   `scared` and `thoughtful` are new, each built from well-known example movies with the v1 method (target = mean
   DNA of the examples, weights from low spread).
2. **Up to 3 moods.** Targets and weights are averaged (weights renormalised).
3. **Feelings.** Caps and floors on the target: drained caps complexity, darkness and intensity; stressed caps
   suspense, darkness and intensity; bored and restless set floors on pace and energy (restless also suspense);
   heartbroken sets a floor on hopefulness and caps darkness; fine_actually changes nothing.
4. **Stateless replay.** The session vector starts at the target and replays the lists: like `+0.3`, super like `+0.6`,
   pass and "Not for me" `-0.15`, "Loved it" `+0.3`, clipped to [0, 1] (the `/v2` `update_session` with these rates).
   Liked, super-liked, passed and seen ids are never returned.
5. **Pipeline.** Existing retrievers and ranker; a **services boost** (movies on the user's services rank higher,
   rentals still allowed and marked); a **never-ending deck** (when fewer than `count` cards pass, the candidate pool
   widens and the vote-count filter relaxes step by step).
6. **Seed mode.** "Swipe more like [title]" blends the seed movie's DNA into the target with weight 0.5.
7. **Match %.** `percent = round(100 * clip((score - lo) / (hi - lo), 0, 1) ** gamma)` on the weighted DNA match
   score, with `lo`, `hi` and `gamma` calibrated on the catalog so typical top cards land between about 75% and
   95%. The mapping is monotonic.
8. **Vibe tags.** A lookup from the strongest DNA dimensions of the movie that also matter for the session
   (inspiration → "Uplifting", darkness → "Dark", humor → "Funny", romance → "Romantic", suspense → "Gripping",
   complexity → "Mind-bending", energy → "High-energy", hopefulness → "Feel-good", realism → "True-to-life",
   intensity → "Intense", pace → "Fast-paced", emotional_intensity → "Emotional"); 2-3 per card.
9. **"Why" sentence.** Built from the top shared vibes, the keywords shared with liked or super-liked movies and the
   most similar liked titles (`related_titles`), e.g. "Hopeful, high-energy and full of heart, like the underdog
   stories you super-liked tonight." With no swipes it uses mood-only wording and `basis: "Based on your mood"`.
10. **Match meter.** likes x4 + super likes x8, capped at 100, `ready` at 75. `lead` = top movie score minus the mean
    of the runners-up (returned for later use).
11. **Deck quality.** Every card has a poster and an overview, never an adult title. Movies with a playable trailer
    are strongly preferred (target: at least 90% of shown cards); others only when the pool runs low. No movie
    repeats within a session.
12. **Consistency.** One function scores a movie for a `SessionState`; cards, details, match and Matches all use it.
13. **Changing the mood** keeps every swipe; only the target changes.

## 5. Data and storage

- **Enrichment** (Data-Pipeline stage `enrich_catalog_details`, touches Part 1): one TMDB call per catalog movie with
  `append_to_response=videos,credits,watch/providers,release_dates,keywords,external_ids,images`, reusing the
  pipeline's TMDB client, cache and rate limiter (at most 40 requests per second). Output
  `data/processed/catalog_full/movie_details.parquet` (DVC-tracked, Great Expectations suite). Trailers are checked
  with YouTube oEmbed (non-2xx = not embeddable; the next candidate is tried; resumable, cached 30 days).
- **OMDb**: IMDb ratings by IMDb id; the most popular titles first within the free daily limit (two daily runs of
  450: `refresh-providers.yml` 06:15 UTC and `omdb-fill.yml` 18:40 UTC), the rest filled lazily on the first
  details request and cached.
- **Backend cache tables** (Alembic `0002`, touches Part 4): `movie_details`, `movie_providers`, `omdb_ratings`,
  plus the account tables `user_settings`, `saved_movies`, `matches`, `seen_ratings`. `movie_providers` is refreshed
  daily by `refresh-providers.yml`.
- **Providers** are canonicalised with `configs/providers_us.yaml` (Netflix, Prime Video, Max, Hulu, Disney+,
  Apple TV+, Peacock, Paramount+ and the long tail by brand).

## 6. Gap list

| Gap | Plan |
|---|---|
| Trailers (playable in the card) | enrichment + oEmbed check; CSP allows `youtube-nocookie.com` frames |
| Cast, crew | enrichment (`credits`) |
| Certification | enrichment (`release_dates`, US) |
| Providers | enrichment (`watch/providers`, US) + daily refresh + canonical mapping |
| IMDb ratings | OMDb batch + lazy fill |
| Backdrops | enrichment (`images` / `backdrop_path`) |
| Keywords | enrichment (`keywords`) |
| Email sign-in | Firebase email-link (passwordless) in Terraform, authorised domains for the Cloud Run URL and `localhost` |
| Saved data | Alembic `0002` + `/api/saved`, `/api/history`, `/api/matches`, `/api/seen` |
| Sharing | signed share tokens + `/s/{token}` Open Graph page |

## 7. Frontend plan

`frontend/` (React 18, strict TypeScript, Vite, Tailwind with the spec's tokens, Manrope, Framer Motion, React
Router, TanStack Query, Zustand persisted to `localStorage`, Firebase Auth). Each step ends with something that runs
in the browser, both on `vite dev` against the local backend and as the build served by FastAPI.

| Step | Result in the browser |
|---|---|
| 1. Skeleton + serving | empty tabs at one URL (`/`, `/mood`, `/swipe`, `/movie/:id-:slug`, `/match`, `/matches`, `/profile`, `/auth/finish`); FastAPI serves `frontend/dist` with an SPA fallback |
| 2. Landing + sign-in sheet | drifting poster wall from `/api/landing/posters`, Find my movie, the sign-in sheet |
| 3. Mood check | 8 moods, up to 3, feelings row, Start swiping |
| 4. Swipe deck | cards from `/api/recommendations`, drag in 4 directions, buttons, keys, mood pill |
| 5. Trailers in cards | muted autoplay behind the top card, fallback to the backdrop |
| 6. Match meter + match screen | meter pill and sheet, auto-reveal at 75%, match screen, share |
| 7. Details page | 30-second preview, ratings, why, cast, where to watch, more like this |
| 8. Seen-it sheet + tutorial | Loved it / Not for me / Rate later, first-time tutorial |
| 9. Matches + Profile | Tonight, Saved, settings, streaming services, trailer settings |
| 10. Sign-in flows | Google and email link, guest → signed-in sync, saved data from the API |
| 11. Polish | laptop layouts, accessibility, loading/error/empty states, light mode, Lighthouse >= 90 |
