import { render } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { vi } from "vitest";
import type { ApiClient } from "@/api/client";
import type { Card, DnaScores, MoodsResponse } from "@/api/types";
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
    why: [
      { dimension: "energy", movie_score: 0.9, target: 0.95, text: "energy" },
      { dimension: "pace", movie_score: 0.8, target: 0.9, text: "pace" },
      { dimension: "suspense", movie_score: 0.7, target: 0.9, text: "suspense" },
    ],
    dna: dna(0.6),
    ...extra,
  };
}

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
  const api: ApiClient = {
    health: vi.fn(async () => ({ status: "ok", model_version: "v", catalog_size: 1 })),
    moods: vi.fn(async () => MOODS),
    createSession: vi.fn(async () => ({
      session_id: "s1",
      mood: "beast_mode",
      current_mood: null,
      cards: [card(1), card(2), card(3)],
      session_dna: dna(),
      n_swipes: 0,
      model_versions: { movie_dna: "m", retriever: "dna", ranker: "score" },
    })),
    sessionCards: vi.fn(async () => ({ cards: [card(1), card(2), card(3)] })),
    swipe: vi.fn(async () => ({
      session_id: "s1",
      next_cards: [card(7), card(8)],
      session_dna: dna(),
      n_swipes: 1,
    })),
    me: vi.fn(async () => ({
      uid: "u1",
      display_name: "Ada",
      email: "ada@example.com",
      n_likes: 1,
      n_sessions: 2,
      profile_dna: dna(0.7),
    })),
    deleteMe: vi.fn(async () => ({ deleted: true })),
    likes: vi.fn(async () => ({
      likes: [
        {
          movie_id: 1,
          title: "Movie 1",
          year: 2001,
          genres: ["action"],
          poster_url: null,
          action: "love" as const,
          liked_at: "2026-12-05T00:00:00Z",
          dna: dna(),
        },
      ],
    })),
    createRoom: vi.fn(async () => ({
      room_id: "r1",
      code: "ABC123",
      mood: "cozy",
      host_uid: "u1",
      members: [],
      status: "open" as const,
    })),
    joinRoom: vi.fn(async () => ({
      room_id: "r1",
      code: "ABC123",
      mood: "cozy",
      host_uid: "u1",
      members: [],
      status: "open" as const,
    })),
    room: vi.fn(async () => ({
      room_id: "r1",
      code: "ABC123",
      mood: "cozy",
      host_uid: "u1",
      status: "open" as const,
      members: [
        { uid: "u1", display_name: "Ada", n_swipes: 1 },
        { uid: "u2", display_name: "Bob", n_swipes: 2 },
      ],
    })),
    roomCards: vi.fn(async () => ({ cards: [card(11), card(12)] })),
    roomSwipe: vi.fn(async () => ({
      session_id: "r1",
      next_cards: [card(13)],
      session_dna: dna(),
      n_swipes: 1,
    })),
    roomResults: vi.fn(async () => ({
      room_id: "r1",
      n_members: 2,
      results: [{ movie: card(11), member_matches: { u1: 0.9, u2: 0.6 }, fairness: 0.75 }],
    })),
    movie: vi.fn(async () => card(1)),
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
