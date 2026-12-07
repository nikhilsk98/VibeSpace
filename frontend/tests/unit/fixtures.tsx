/** Test helpers: a fake API client, a fake auth service, cards, and a router + query wrapper. */
import type { ReactElement, ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { vi } from "vitest";
import type { ApiClient } from "@/api/client";
import type { Card, MatchResponse, MovieDetails } from "@/api/types";
import type { AuthService, AuthUser } from "@/lib/auth";
import { setServices } from "@/services";

export function card(id: number, over: Partial<Card> = {}): Card {
  return {
    id,
    slug: `movie-${id}-2001`,
    title: `Movie ${id}`,
    year: 2001,
    runtime: 118,
    genres: ["Drama", "Sport"],
    certification: "PG",
    intro: `Intro of movie ${id}.`,
    poster_url: `https://image.tmdb.org/t/p/w342/p${id}.jpg`,
    backdrop_url: `https://image.tmdb.org/t/p/w780/b${id}.jpg`,
    trailer: id % 2 ? { youtube_key: `yt${id}`, start_seconds: 0, playable: true } : null,
    match_percent: 90 - (id % 10),
    vibe_tags: ["Uplifting", "Gripping"],
    cast: [
      { name: "Sylvester Stallone", photo_url: null },
      { name: "Talia Shire", photo_url: "https://image.tmdb.org/t/p/w185/t.jpg" },
    ],
    providers: {
      stream: [
        {
          id: 8,
          name: "Netflix",
          short_name: "Netflix",
          logo_url: "https://image.tmdb.org/t/p/w92/n.jpg",
          is_user_service: true,
          tier: "major_subscription",
        },
        {
          id: 1899,
          name: "Max",
          short_name: "Max",
          logo_url: "https://image.tmdb.org/t/p/w92/m.jpg",
          is_user_service: false,
          tier: "major_subscription",
        },
      ],
      rent: [
        {
          id: 2,
          name: "Apple TV",
          short_name: "Apple",
          logo_url: "https://image.tmdb.org/t/p/w92/a.jpg",
          is_user_service: false,
          tier: "other",
        },
      ],
      buy: [],
      attribution: "JustWatch",
    },
    availability_summary: "Netflix ✓",
    ...over,
  };
}

export function details(id: number, over: Partial<MovieDetails> = {}): MovieDetails {
  return {
    ...card(id),
    overview: `The full story of movie ${id}.`,
    director: "John G. Avildsen",
    writers: ["Sylvester Stallone"],
    release_date: "2001-06-01",
    language: "English",
    cast_full: [
      { name: "Sylvester Stallone", character: "Rocky", photo_url: null },
      { name: "Talia Shire", character: "Adrian", photo_url: "https://image.tmdb.org/t/p/w185/t.jpg" },
    ],
    ratings: { match_percent: card(id).match_percent, imdb: 8.1, tmdb: 7.8 },
    why: {
      text: "Hopeful and full of heart.",
      related_titles: [{ id: 3, title: "Movie 3" }],
      tags: ["Uplifting"],
      basis: "Based on your mood",
    },
    keywords: ["boxing", "underdog"],
    facts: { certification: "PG", language: "English", runtime_text: "1h 58m", release_year: 2001 },
    more_like_this: [card(11), card(12), card(13), card(14)],
    ...over,
  };
}

export function matchResult(id = 1): MatchResponse {
  return {
    // as the API does: the match % is the movie's live % (both computed from the session at reveal)
    movie: card(id, { match_percent: 92 }),
    match_percent: 92,
    why: {
      text: "Hopeful, high-energy and full of heart.",
      related_titles: [],
      tags: ["Uplifting"],
      basis: "Based on your mood and swipes",
    },
    availability_text: "On Netflix ✓ and Max",
    runners_up: [card(21), card(22), card(23)],
    meter_percent: 76,
    meter: {
      percent: 76,
      ready: true,
      lead: 0,
      reason: "Ready to reveal your match.",
      components: { fit: 41, consistency: 15, lead: 20 },
    },
  };
}

/**
 * The v2.1 meter the fake API returns for a session, like the real one does for every request: here simply likes x4
 * + super likes x8 (the real API scores fit, consistency and lead), ready at 75.
 */
export function fakeMeter(body: { liked?: number[]; superliked?: number[] }) {
  const percent = Math.min(100, (body.liked?.length ?? 0) * 4 + (body.superliked?.length ?? 0) * 8);
  return {
    percent,
    ready: percent >= 75,
    lead: 0,
    reason: percent ? "Your likes are pointing one way." : "Like a few movies and the meter starts to fill.",
    components: { fit: percent, consistency: 0, lead: 0 },
  };
}

export function fakeApi(over: Partial<ApiClient> = {}): ApiClient {
  let next = 100;
  const api: ApiClient = {
    health: vi.fn(async () => ({
      status: "ok" as const,
      catalog_size: 10,
      deck_movies: 10,
      playable_trailers: 10,
      details_version: "v-test",
      mood_mapping: "v1",
      retriever: ["two_tower"],
      ranker: "lightgbm",
      imdb_ratings: false,
    })),
    config: vi.fn(async () => ({ firebase: null, auth_emulator_host: null })),
    moods: vi.fn(async () => ({ moods: [], feelings: [] })),
    services: vi.fn(async () => ({
      providers: [
        { id: 8, name: "Netflix", short_name: "Netflix", logo_url: "" },
        { id: 9, name: "Prime Video", short_name: "Prime", logo_url: "" },
        { id: 1899, name: "Max", short_name: "Max", logo_url: "" },
      ],
      attribution: "JustWatch" as const,
    })),
    posters: vi.fn(async () => ({
      posters: ["https://image.tmdb.org/t/p/w342/a.jpg", "https://image.tmdb.org/t/p/w342/b.jpg"],
    })),
    recommendations: vi.fn(async (body) => ({
      cards: Array.from({ length: body.count ?? 10 }, () => card(next++)),
      meter: fakeMeter(body),
    })),
    match: vi.fn(async () => matchResult()),
    movie: vi.fn(async (v) => details(Number(String(v).split("-")[0]))),
    similar: vi.fn(async () => ({ cards: [card(31), card(32)] })),
    share: vi.fn(async () => ({ url: "https://vibespace.test/s/abc" })),
    event: vi.fn(async () => undefined),
    me: vi.fn(async () => ({
      display_name: "Alex",
      email: "alex@example.com",
      photo_url: null,
      services: [],
      theme: "dark" as const,
      trailer_autoplay: true,
      trailer_sound: false,
    })),
    updateMe: vi.fn(async (b) => ({
      display_name: "Alex",
      email: "alex@example.com",
      photo_url: null,
      services: b.services ?? [],
      theme: b.theme ?? "dark",
      trailer_autoplay: b.trailer_autoplay ?? true,
      trailer_sound: b.trailer_sound ?? false,
    })),
    deleteMe: vi.fn(async () => undefined),
    resetTaste: vi.fn(async () => undefined),
    saved: vi.fn(async () => ({
      items: [{ movie: card(41), source: "manual" as const, saved_at: "2026-12-02T20:00:00Z" }],
    })),
    save: vi.fn(async (id) => ({
      movie: card(id),
      source: "manual" as const,
      saved_at: "2026-12-05T20:00:00Z",
    })),
    unsave: vi.fn(async () => undefined),
    history: vi.fn(async () => ({
      items: [
        {
          id: "m1",
          matched_at: "2026-12-02T20:00:00Z",
          moods: ["cozy"],
          feeling: null,
          movie: card(51),
          match_percent: 91,
        },
      ],
    })),
    addMatch: vi.fn(async (b) => ({
      id: "m2",
      matched_at: "2026-12-05T20:00:00Z",
      moods: b.moods,
      feeling: null,
      movie: card(b.movie_id),
      match_percent: b.match_percent,
    })),
    swipes: vi.fn(async (b) => ({ stored: b.swipes?.length ?? 0, synced: Boolean(b.guest_sync) })),
    clearTonight: vi.fn(async () => undefined),
    seen: vi.fn(async () => undefined),
    ...over,
  };
  return api;
}

export function fakeAuth(
  user: AuthUser | null = null,
  over: Partial<AuthService> = {},
): AuthService & { emit(u: AuthUser | null): void } {
  const listeners = new Set<(u: AuthUser | null) => void>();
  let current = user;
  return {
    available: true,
    onChange(listener) {
      listeners.add(listener);
      listener(current);
      return () => listeners.delete(listener);
    },
    signInWithGoogle: vi.fn(async () => {
      current = { uid: "u1", displayName: "Alex", email: "alex@example.com", photoURL: null };
      listeners.forEach((l) => l(current));
    }),
    sendEmailLink: vi.fn(async () => undefined),
    isEmailLink: vi.fn(async () => true),
    completeEmailLink: vi.fn(async () => {
      current = { uid: "u2", displayName: null, email: "sam@example.com", photoURL: null };
      listeners.forEach((l) => l(current));
    }),
    signOut: vi.fn(async () => {
      current = null;
      listeners.forEach((l) => l(null));
    }),
    getIdToken: vi.fn(async () => (current ? "token" : null)),
    emit(u) {
      current = u;
      listeners.forEach((l) => l(u));
    },
    ...over,
  };
}

/** Renders the current path (data-testid="location") so tests can assert navigation. */
function LocationProbe() {
  const { pathname, search } = useLocation();
  return (
    <span data-testid="location" hidden>
      {pathname + search}
    </span>
  );
}

export function renderAt(
  ui: ReactElement | null,
  path: string | { pathname: string; state?: unknown } = "/",
  routes?: ReactNode,
  api: ApiClient = fakeApi(),
) {
  setServices({ api });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const result = render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        {routes ? <Routes>{routes}</Routes> : ui}
        <LocationProbe />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return { ...result, api, client };
}

export function at(path: string, element: ReactElement) {
  return <Route path={path} element={element} />;
}
