import { render } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { vi } from "vitest";
import type { ApiClient } from "@/api/client";
import type { Card, CardsMeta, DnaScores, Member, MoodsResponse, Room } from "@/api/types";
import type { AuthService, AuthUser } from "@/lib/auth";
import { makeQueryClient } from "@/lib/query";
import { DIMENSIONS } from "@/lib/dna";
import { AppProviders } from "@/providers";
import { routes } from "@/routes";
import { useAuthStore } from "@/store/auth";
import { useDeckStore } from "@/store/deck";

export const USER: AuthUser = { uid: "u1", displayName: "Ada", email: "ada@example.com", photoURL: null };

export function dna(value = 0.5): DnaScores {
  return Object.fromEntries(DIMENSIONS.map((d) => [d, value])) as DnaScores;
}

export function card(id: number, extra: Partial<Card> = {}): Card {
  return {
    movie_id: id,
    title: `Movie ${id}`,
    year: 2000 + (id % 20),
    genres: ["action", "science_fiction"],
    runtime: 120,
    language: "en",
    poster_url: null,
    trailer_url: `https://www.youtube.com/watch?v=t${id}`,
    match_score: 0.9,
    rank_score: 0.9,
    sources: ["dna_knn"],
    why: [
      { dimension: "energy", movie_score: 0.9, target: 0.95, text: "energy" },
      { dimension: "pace", movie_score: 0.8, target: 0.9, text: "pace" },
      { dimension: "suspense", movie_score: 0.7, target: 0.9, text: "suspense" },
    ],
    ...extra,
  };
}

export const META: CardsMeta = {
  retrievers: ["dna_knn"],
  ranker: "score",
  catalog_version: "c1",
  candidates: 10,
  after_filters: 10,
  fallbacks: [],
  timings_ms: {},
};

export const MEMBERS: Member[] = [
  { member: 1, display_name: "Ada", is_you: true, swipes: 1 },
  { member: 2, display_name: "Bob", is_you: false, swipes: 2 },
];

export function room(extra: Partial<Room> = {}): Room {
  return {
    code: "ABC123",
    mood: "cozy",
    current_mood: null,
    filters: {},
    status: "open",
    members: MEMBERS,
    cards: [card(11), card(12)],
    meta: META,
    ...extra,
  };
}

const FILTERS = { languages: [], max_runtime: null, exclude_genres: [] };

export const MOODS: MoodsResponse = {
  version: "v1",
  moods: [
    {
      id: "beast_mode",
      name: "Beast Mode",
      emoji: "🔥",
      description: "Action.",
      examples: ["A"],
      top_dimensions: ["energy"],
    },
    {
      id: "cozy",
      name: "Cozy",
      emoji: "☕",
      description: "Warm.",
      examples: ["B"],
      top_dimensions: ["hopefulness"],
    },
  ],
  current_moods: [{ id: "tired", name: "Tired", limits: { complexity: { max: 0.5 } } }],
};

export function fakeAuth(user: AuthUser | null = USER): AuthService & { emit(u: AuthUser | null): void } {
  let listener: ((u: AuthUser | null) => void) | null = null;
  return {
    onChange: (l) => {
      listener = l;
      l(user);
      return () => {
        listener = null;
      };
    },
    signInWithGoogle: vi.fn(async () => listener?.(USER)),
    signOut: vi.fn(async () => listener?.(null)),
    getIdToken: vi.fn(async () => "token"),
    emit: (u) => listener?.(u),
  };
}

export function fakeApi(overrides: Partial<ApiClient> = {}): ApiClient {
  const swipeOutcome = { replayed: false, session_dna: dna(), profile_likes: 1 };
  const api: ApiClient = {
    health: vi.fn(async () => ({
      status: "ok" as const,
      environment: "test",
      database: { status: "ok" as const },
      redis: { status: "ok" as const },
      catalog_version: "c1",
      catalog_size: 1,
      recommendable: 1,
      retriever: ["dna_knn"],
      ranker: "score",
      plugins: {},
    })),
    moods: vi.fn(async () => MOODS),
    createSession: vi.fn(async () => ({
      session_id: "s1",
      cards: [card(1), card(2), card(3)],
      meta: META,
      mood: "beast_mode",
      current_mood: null,
      filters: FILTERS,
      target_dna: dna(),
      started_at: "2026-12-05T00:00:00Z",
    })),
    sessionCards: vi.fn(async () => ({ session_id: "s1", cards: [card(1), card(2), card(3)], meta: META })),
    swipe: vi.fn(async (_id: string, movieId: number, action) => ({
      session_id: "s1",
      cards: [card(7), card(8)],
      meta: META,
      swipe: { ...swipeOutcome, movie_id: movieId, action },
    })),
    me: vi.fn(async () => ({
      user_id: "u1",
      display_name: "Ada",
      created_at: "2026-12-01T00:00:00Z",
      profile: { dna: dna(0.7), n_likes: 1, history_weight: 0.1667 },
      stats: { sessions: 2, swipes: 3, likes: 0, loves: 1, skips: 2, rooms: 0 },
    })),
    deleteMe: vi.fn(async () => undefined),
    likes: vi.fn(async () => ({
      items: [
        {
          movie_id: 1,
          title: "Movie 1",
          year: 2001,
          genres: ["action"],
          poster_url: null,
          action: "love" as const,
          liked_at: "2026-12-05T00:00:00Z",
        },
      ],
      next_page_token: null,
    })),
    createRoom: vi.fn(async () => room({ members: [MEMBERS[0] as Member] })),
    joinRoom: vi.fn(async () => room()),
    roomSwipe: vi.fn(async (_code: string, movieId: number, action) => ({
      ...room({ cards: [card(13)] }),
      swipe: { ...swipeOutcome, movie_id: movieId, action },
    })),
    roomResults: vi.fn(async () => ({
      code: "ABC123",
      status: "open",
      members: MEMBERS,
      match_found: false,
      results: [
        {
          movie_id: 11,
          title: "Movie 11",
          fairness_score: 0.75,
          mean_match: 0.75,
          min_match: 0.6,
          everyone_liked: false,
          members: [
            { member: 1, display_name: "Ada", is_you: true, match: 0.9, action: "like" as const },
            { member: 2, display_name: "Bob", is_you: false, match: 0.6, action: null },
          ],
        },
      ],
    })),
    movie: vi.fn(async () => ({
      movie_id: 1,
      title: "Movie 1",
      has_dna_labels: true,
      dna: dna(0.6),
    })),
    ...overrides,
  };
  return api;
}

export function renderApp(path: string, opts: { api?: ApiClient; auth?: ReturnType<typeof fakeAuth> } = {}) {
  useAuthStore.setState({ status: "loading", user: null });
  useDeckStore.setState({ decks: {} });
  const api = opts.api ?? fakeApi();
  const auth = opts.auth ?? fakeAuth();
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  const queryClient = makeQueryClient();
  queryClient.setDefaultOptions({
    queries: { retry: false, staleTime: 30_000 },
    mutations: { retry: false },
  });
  const view = render(
    <AppProviders auth={auth} apiBaseUrl="http://api.test" api={api} queryClient={queryClient}>
      <RouterProvider router={router} />
    </AppProviders>,
  );
  return { ...view, api, auth, router };
}
