/** v2.1 frontend: the newer meter object, seen movies never suggested again, the session header, the About line. */
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createApiClient } from "@/api/client";
import type { ApiHealth, Card } from "@/api/types";
import { HowItWorks } from "@/components/HowItWorks";
import { cleanMatch, cleanTonight, deckExcluded, matchExcluded } from "@/lib/exclude";
import { aboutLine } from "@/lib/format";
import { meterView, serverMeter } from "@/lib/meter";
import Swipe from "@/pages/Swipe";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { refill, useDeck } from "@/store/deck";
import { freshSession, useSession, type SwipeRecord } from "@/store/session";
import { useSettings } from "@/store/settings";
import { at, card, fakeApi, matchResult, renderAt } from "./fixtures";

const NEW_METER = {
  percent: 81,
  ready: true,
  reason: "Your likes agree on fast, funny movies.",
  components: { fit: 0.8, consistency: 0.7, lead: 0.2 },
};

function swipe(id: number, action: SwipeRecord["action"]): SwipeRecord {
  return { id, action, at: 0, card: card(id), position: 0 };
}

beforeEach(() => {
  useDeck.setState({
    key: "",
    cards: [],
    loading: false,
    error: null,
    exhausted: false,
    generation: 0,
    meter: null,
  });
  useSession.setState({ ...freshSession(), moods: ["cozy"] });
  useAuth.setState({ user: null, available: true });
  useSettings.setState({ services: [], tutorialSeen: true });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("meter object", () => {
  it("keeps only the newer shape and falls back to the likes count for the older one", () => {
    expect(serverMeter({ percent: 40, ready: false, lead: 3 })).toBeNull();
    expect(serverMeter(null)).toBeNull();
    expect(serverMeter({ ...NEW_METER, percent: 140.4 })).toEqual({
      percent: 100,
      ready: true,
      reason: NEW_METER.reason,
      server: true,
    });
    const swipes = [swipe(1, "superlike"), swipe(2, "like")];
    expect(meterView(swipes, null)).toEqual({ percent: 12, ready: false, reason: null, server: false });
    expect(meterView(swipes, serverMeter(NEW_METER))?.percent).toBe(81);
  });

  it("stores the newer meter from the deck response and shows its reason in the meter sheet", async () => {
    const api = fakeApi({
      recommendations: vi.fn(async () => ({
        cards: [card(1), card(2), card(3), card(4)],
        meter: { ...NEW_METER, percent: 30, ready: false },
      })),
    });
    renderAt(null, "/swipe", [at("/swipe", <Swipe />), at("/match", <p>match</p>)], api);
    await screen.findByTestId("top-card");
    fireEvent.click(screen.getByRole("button", { name: /^Match 30%, open the match meter$/ }));
    expect(screen.getByTestId("meter-reason")).toHaveTextContent(NEW_METER.reason);
    expect(screen.getByText(/When we're confident we reveal it automatically/)).toBeInTheDocument();
  });

  it("reveals the match when the API says the meter is ready, even below 75% of likes", async () => {
    let calls = 0;
    const api = fakeApi({
      recommendations: vi.fn(async () => {
        calls += 1;
        const meter = calls === 1 ? { ...NEW_METER, percent: 10, ready: false } : NEW_METER;
        return { cards: [card(10 + calls * 10), card(11 + calls * 10), card(12 + calls * 10)], meter };
      }),
    });
    renderAt(null, "/swipe", [at("/swipe", <Swipe />), at("/match", <p>match</p>)], api);
    await screen.findByTestId("top-card");
    fireEvent.click(screen.getByRole("button", { name: "Like" }));
    expect(await screen.findByText("match")).toBeInTheDocument();
    expect(useSession.getState().autoRevealed).toBe(true);
  });

  it("does not reveal on a pass alone, whatever the meter says", async () => {
    const api = fakeApi({
      recommendations: vi.fn(async () => ({ cards: [card(1), card(2)], meter: NEW_METER })),
    });
    renderAt(null, "/swipe", [at("/swipe", <Swipe />), at("/match", <p>match</p>)], api);
    await screen.findByTestId("top-card");
    fireEvent.click(screen.getByRole("button", { name: "Pass" }));
    await waitFor(() => expect(useSession.getState().swipes).toHaveLength(1));
    expect(screen.queryByText("match")).not.toBeInTheDocument();
    expect(useSession.getState().autoRevealed).toBe(false);
  });
});

describe("seen movies are never suggested again", () => {
  it("sends seen (with rating), passed, liked and super-liked ids with every deck request", async () => {
    const api = fakeApi();
    setServices({ api });
    useSession.setState({
      swipes: [swipe(1, "like"), swipe(2, "superlike"), swipe(3, "pass"), swipe(4, "seen")],
      seen: [
        { id: 4, rating: null },
        { id: 5, rating: "loved" as const },
      ],
    });
    await refill();
    const body = vi.mocked(api.recommendations).mock.calls[0]?.[0];
    expect(body).toMatchObject({ liked: [1], superliked: [2], passed: [3] });
    expect(body?.seen).toEqual([
      { id: 4, rating: null },
      { id: 5, rating: "loved" },
    ]);
  });

  it("drops seen and swiped movies from the deck even when the API returns them", async () => {
    const api = fakeApi({
      recommendations: vi.fn(async () => ({
        cards: [card(1), card(2), card(3), card(4), card(5)],
        meter: { percent: 0, ready: false, lead: 0 },
      })),
    });
    setServices({ api });
    useSession.setState({ swipes: [swipe(1, "pass")], seen: [{ id: 3, rating: null }] });
    await refill();
    expect(useDeck.getState().cards.map((c) => c.id)).toEqual([2, 4, 5]);
    // marking a movie seen elsewhere takes it off the deck at once
    useSession.getState().rateSeen(4, null);
    expect(useDeck.getState().cards.map((c) => c.id)).toEqual([2, 5]);
  });

  it("removes seen and passed movies from the match and its runners-up; liked ones stay", () => {
    const base = matchResult(1);
    const result = { ...base, runners_up: [card(2), card(3), card(4)] };
    const data = {
      swipes: [swipe(2, "pass"), swipe(4, "like")],
      seen: [{ id: 3, rating: null }],
    };
    expect([...deckExcluded(data)].sort()).toEqual([2, 3, 4]);
    const excluded = matchExcluded(data);
    expect(cleanMatch(result, excluded)?.runners_up.map((c: Card) => c.id)).toEqual([4]);
    expect(cleanMatch(result, new Set([1]))).toBeNull();
    const tonight = { result, moods: ["cozy" as const], at: 0 };
    expect(cleanTonight(tonight, new Set())).toBe(tonight);
    expect(cleanTonight(tonight, new Set([1]))).toBeNull();
  });
});

describe("session id and About line", () => {
  it("sends the guest session id with requests and reads a degraded health body", async () => {
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ status: "degraded" }), { status: 503 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const api = createApiClient(
      "",
      async () => null,
      () => "abc-123",
    );
    await expect(api.health()).resolves.toMatchObject({ status: "degraded" });
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect((init.headers as Record<string, string>)["X-Session-ID"]).toBe("abc-123");
    // anything that isn't a plain id is left out
    await createApiClient(
      "",
      async () => null,
      () => "bad id\n",
    ).health();
    const bad = (fetchMock.mock.calls[1] as unknown as [string, RequestInit])[1];
    expect((bad.headers as Record<string, string>)["X-Session-ID"]).toBeUndefined();
  });

  it("names the model versions, falling back to what older APIs report", () => {
    const old = {
      status: "ok",
      catalog_size: 1,
      deck_movies: 1,
      playable_trailers: 1,
      details_version: "2026-11",
      mood_mapping: "v1",
      retriever: [],
      ranker: "lightgbm",
      imdb_ratings: true,
    } satisfies ApiHealth;
    expect(aboutLine(old)).toBe("Movie DNA mapping v1 · ranker lightgbm · catalog 2026-11");
    expect(
      aboutLine({
        ...old,
        model_versions: { movie_dna: "v1", two_tower: "tt-7", ranker: "rk-3", signals: null },
      }),
    ).toBe("Movie DNA v1 · two-tower tt-7 · ranker rk-3");
    expect(aboutLine(undefined)).toBeNull();
  });

  it("shows the About line in How VibeSpace works", async () => {
    const api = fakeApi({
      health: vi.fn(async () => ({
        ...(await fakeApi().health()),
        model_versions: {
          movie_dna: "v1",
          two_tower: "tt-7",
          ranker: "rk-3",
          catalog_dna: "cd-2",
          signals: "s-1",
        },
      })),
    });
    setServices({ api });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <HowItWorks onClose={() => undefined} />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await waitFor(() =>
      expect(screen.getByTestId("about-models")).toHaveTextContent(
        "About: Movie DNA v1 · two-tower tt-7 · ranker rk-3 · catalog DNA cd-2 · signals s-1",
      ),
    );
  });
});
