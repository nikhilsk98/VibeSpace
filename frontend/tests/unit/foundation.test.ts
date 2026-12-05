import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, createApiClient } from "@/api/client";
import { authErrorText, noAuth } from "@/lib/auth";
import {
  clock,
  initials,
  movieIdOf,
  moviePath,
  providerChips,
  providerName,
  runtimeText,
  shortDate,
  yearAvailability,
} from "@/lib/format";
import { feelingLabel, moodLabel, moodsText } from "@/lib/moods";
import { loadYouTube, resetYouTube, youtubeWatchUrl } from "@/lib/youtube";
import { getAuth, initAuth, setServices } from "@/services";
import { useAuth } from "@/store/auth";
import {
  freshSession,
  idsOf,
  meterPercent,
  SESSION_IDLE_MS,
  sessionState,
  useSession,
} from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";
import { card, fakeApi } from "./fixtures";

function respond(status: number, body?: unknown, raw?: string) {
  return vi.fn(
    async () => new Response(raw ?? (body === undefined ? null : JSON.stringify(body)), { status }),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("API client", () => {
  it("calls the right endpoint with a request id and parses JSON", async () => {
    const fetchMock = respond(200, { cards: [], meter: { percent: 0, ready: false, lead: 0 } });
    vi.stubGlobal("fetch", fetchMock);
    const api = createApiClient("https://x.test/");
    await api.recommendations({ moods: ["cozy"] } as never);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("https://x.test/api/recommendations");
    expect(init.method).toBe("POST");
    const headers = init.headers as Record<string, string>;
    expect(headers["X-Request-ID"]).toBeTruthy();
    expect(headers["Content-Type"]).toBe("application/json");
    expect(headers.Authorization).toBeUndefined();
  });

  it("covers every endpoint path", async () => {
    const fetchMock = respond(200, {});
    vi.stubGlobal("fetch", fetchMock);
    const api = createApiClient("", async () => "tok");
    const state = { moods: ["cozy" as const] };
    await Promise.all([
      api.config(),
      api.moods(),
      api.services(),
      api.posters(),
      api.match(state),
      api.movie("12-a b", {}),
      api.similar(12, state),
      api.share({ movie_id: 1, moods: ["cozy"], match_percent: 90 } as never),
      api.event({ session_id: "s", moods: ["cozy"], movie_id: 1, action: "like", position: 0 }),
      api.me(),
      api.updateMe({ theme: "light" } as never),
      api.deleteMe(),
      api.resetTaste(),
      api.saved(),
      api.save(5),
      api.unsave(5),
      api.history(),
      api.addMatch({ movie_id: 1, moods: ["cozy"], match_percent: 90 } as never),
      api.swipes({ moods: ["cozy"], guest_sync: false }),
      api.clearTonight(),
      api.seen(5, "loved"),
    ]);
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    const paths = calls.map(([u, i]) => `${i.method} ${u}`);
    expect(paths).toContain("POST /api/movies/12-a%20b");
    expect(paths).toContain("DELETE /api/saved/5");
    expect(paths).toContain("GET /api/providers?region=US");
    expect(paths).toContain("POST /api/seen");
    expect(calls.find(([u]) => u === "/api/events")?.[1].keepalive).toBe(true);
    expect((calls.find(([u]) => u === "/api/me")?.[1].headers as Record<string, string>).Authorization).toBe(
      "Bearer tok",
    );
  });

  it("refuses signed-in calls without a token", async () => {
    vi.stubGlobal("fetch", respond(200, {}));
    await expect(createApiClient().saved()).rejects.toMatchObject({ status: 401, code: "unauthenticated" });
  });

  it("maps errors, 204 and offline", async () => {
    vi.stubGlobal("fetch", respond(404, { error: { code: "not_found", message: "No such movie" } }));
    await expect(createApiClient().movie(1, {})).rejects.toEqual(
      new ApiError(404, "not_found", "No such movie"),
    );
    vi.stubGlobal("fetch", respond(503, undefined, "<html>"));
    await expect(createApiClient().moods()).rejects.toMatchObject({ code: "unavailable", status: 503 });
    vi.stubGlobal("fetch", respond(422, { error: "bad" }));
    await expect(createApiClient().moods()).rejects.toMatchObject({ code: "error" });
    vi.stubGlobal("fetch", respond(400, { error: { message: "" } }));
    await expect(createApiClient().moods()).rejects.toMatchObject({ message: "Request failed (400)" });
    vi.stubGlobal("fetch", respond(204));
    await expect(createApiClient("", async () => "t").clearTonight()).resolves.toBeUndefined();
    vi.stubGlobal("fetch", respond(200, undefined, ""));
    await expect(createApiClient().moods()).resolves.toBeNull();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("network");
      }),
    );
    await expect(createApiClient().moods()).rejects.toMatchObject({ code: "offline" });
  });
});

describe("format", () => {
  it("formats runtimes, initials, clocks, dates and paths", () => {
    expect(runtimeText(118)).toBe("1h 58m");
    expect(runtimeText(120)).toBe("2h");
    expect(runtimeText(45)).toBe("45m");
    expect(runtimeText(null)).toBeNull();
    expect(initials("Sylvester Stallone")).toBe("SS");
    expect(initials("Cher")).toBe("C");
    expect(initials("  ")).toBe("?");
    expect(clock(72.9)).toBe("1:12");
    expect(clock(-3)).toBe("0:00");
    expect(shortDate("2026-12-02T20:00:00")).toBe("Dec 2");
    expect(shortDate("nope")).toBe("");
    expect(moviePath({ id: 7, slug: "rocky-1976" })).toBe("/movie/7-rocky-1976");
    expect(movieIdOf("7-rocky-1976")).toBe(7);
    expect(movieIdOf("rocky")).toBeNull();
    expect(movieIdOf(undefined)).toBeNull();
  });

  it("builds provider chips and availability lines", () => {
    const c = card(3);
    const netflix = c.providers.stream[0] as (typeof c.providers.stream)[number];
    expect(providerChips(c)[0]).toEqual({ label: "Netflix", kind: "mine" });
    expect(
      providerChips({ providers: { stream: [], rent: [], buy: [netflix], attribution: "JustWatch" } }),
    ).toEqual([{ label: "Buy: Netflix", kind: "rent" }]);
    expect(providerName(netflix)).toBe("Netflix ✓");
    expect(yearAvailability({ year: 2016, availability_summary: "rent only" })).toBe("2016 · Rent only");
    expect(yearAvailability({ year: null, availability_summary: "Netflix ✓" })).toBe("Netflix ✓");
  });

  it("labels moods and feelings", () => {
    expect(moodLabel("mind_blown")).toBe("Mind-blown");
    expect(moodLabel("x")).toBe("x");
    expect(feelingLabel("fine_actually")).toBe("Fine, actually");
    expect(feelingLabel("x")).toBe("x");
    expect(moodsText(["hyped", "in_love"])).toBe("Hyped + In love");
  });
});

describe("auth helpers", () => {
  it("explains errors in plain words", () => {
    expect(authErrorText({ code: "auth/popup-closed-by-user" })).toMatch(/closed/);
    expect(authErrorText({ code: "auth/invalid-email" })).toMatch(/doesn't look right/);
    expect(authErrorText({ code: "auth/expired-action-code" })).toMatch(/expired/);
    expect(authErrorText({ code: "auth/network-request-failed" })).toMatch(/offline/);
    expect(authErrorText({ code: "auth/too-many-requests" })).toMatch(/Too many/);
    expect(authErrorText({ code: "auth/unauthorized-domain" })).toMatch(/isn't available here/);
    expect(authErrorText(new Error("Custom"))).toBe("Custom");
    expect(authErrorText(new Error("Firebase: x"))).toBe("Sign-in didn't work. Try again.");
    expect(authErrorText(null)).toBe("Sign-in didn't work. Try again.");
  });

  it("noAuth is a guest-only service", async () => {
    const seen: unknown[] = [];
    noAuth.onChange((u) => seen.push(u))();
    expect(seen).toEqual([null]);
    await expect(noAuth.signInWithGoogle()).rejects.toThrow();
    await expect(noAuth.sendEmailLink("a@b.c", "/")).rejects.toThrow();
    await expect(noAuth.completeEmailLink("a@b.c", "/")).rejects.toThrow();
    await expect(noAuth.isEmailLink("/")).resolves.toBe(false);
    await expect(noAuth.getIdToken()).resolves.toBeNull();
    await expect(noAuth.signOut()).resolves.toBeUndefined();
  });

  it("initAuth stays guest-only without a config, or when the config fails", async () => {
    const api = fakeApi();
    vi.mocked(api.config).mockResolvedValueOnce({ firebase: null } as never);
    setServices({ api, auth: noAuth });
    expect((await initAuth()).available).toBe(false);
    vi.mocked(api.config).mockRejectedValueOnce(new Error("down"));
    expect(await initAuth()).toBe(noAuth);
    expect(getAuth()).toBe(noAuth);
  });
});

describe("YouTube loader", () => {
  it("builds watch links", () => {
    expect(youtubeWatchUrl("abc")).toBe("https://www.youtube.com/watch?v=abc");
    expect(youtubeWatchUrl("a b", 30)).toBe("https://www.youtube.com/watch?v=a%20b&t=30s");
  });

  it("resolves when the API calls back, and reuses a loaded API", async () => {
    resetYouTube();
    delete window.YT;
    const p = loadYouTube(1000);
    const script = document.head.querySelector<HTMLScriptElement>('script[src*="iframe_api"]');
    expect(script).not.toBeNull();
    window.YT = {
      Player: vi.fn() as never,
      PlayerState: { ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3, CUED: 5 },
    };
    window.onYouTubeIframeAPIReady?.();
    await expect(p).resolves.toBe(window.YT);
    await expect(loadYouTube()).resolves.toBe(window.YT);
    script?.remove();
    delete window.YT;
  });

  it("rejects when blocked or too slow", async () => {
    resetYouTube();
    const blocked = loadYouTube(1000);
    document.head
      .querySelector<HTMLScriptElement>('script[src*="iframe_api"]')
      ?.onerror?.(new Event("error"));
    await expect(blocked).rejects.toThrow(/blocked/);
    vi.useFakeTimers();
    resetYouTube();
    const slow = loadYouTube(50);
    vi.advanceTimersByTime(60);
    await expect(slow).rejects.toThrow(/did not load/);
    resetYouTube();
    const empty = loadYouTube(1000);
    window.onYouTubeIframeAPIReady?.();
    await expect(empty).rejects.toThrow(/did not load/);
    document.head.querySelectorAll('script[src*="iframe_api"]').forEach((s) => s.remove());
  });
});

describe("stores", () => {
  it("session: swipes, undo, seen answers, meter, request body, clearing and idle expiry", () => {
    useSession.setState({ ...freshSession(), moods: ["hyped"], feeling: "drained" });
    const s = () => useSession.getState();
    s().swipe(card(1), "like", 0);
    s().swipe(card(2), "superlike", 1);
    s().swipe(card(3), "seen", 2);
    s().swipe(card(3), "seen", 3);
    s().rateSeen(3, "loved");
    s().setSeed({ id: 2, title: "Movie 2" });
    expect(meterPercent(s().swipes)).toBe(12);
    expect(idsOf(s().swipes, "superlike")).toEqual([2]);
    const body = sessionState(s(), [8]);
    expect(body).toMatchObject({
      moods: ["hyped"],
      feeling: "drained",
      services: [8],
      liked: [1],
      superliked: [2],
      seen: [{ id: 3, rating: "loved" }],
      seed_movie_id: 2,
    });
    expect(sessionState({ ...s(), moods: [], feeling: null, seedMovieId: null }, []).moods).toEqual(["cozy"]);
    expect(s().undo()?.id).toBe(3);
    expect(s().seen).toEqual([]);
    useSession.setState({ swipes: [] });
    expect(s().undo()).toBeNull();
    s().swipe(card(4), "pass", 0);
    s().setMatch({ result: {} as never, moods: ["hyped"], at: 1 } as never);
    s().setAutoRevealed(true);
    s().markSynced("u1");
    const id = s().sessionId;
    s().clearTonight();
    expect(s()).toMatchObject({ swipes: [], match: null, moods: ["hyped"], syncedUid: "u1" });
    expect(s().sessionId).not.toBe(id);
    s().swipe(card(5), "like", 0);
    s().expireIfIdle(Date.now() + 1000);
    expect(s().swipes).toHaveLength(1);
    s().expireIfIdle(Date.now() + SESSION_IDLE_MS + 1000);
    expect(s().swipes).toHaveLength(0);
    expect(
      meterPercent(
        Array.from({ length: 20 }, (_, i) => ({
          id: i,
          action: "superlike" as const,
          card: card(i),
          at: 0,
          position: i,
        })),
      ),
    ).toBe(100);
  });

  it("settings, auth and ui", () => {
    const st = () => useSettings.getState();
    st().setTheme("light");
    st().setAutoplay(false);
    st().setSound(true);
    st().setServices([8, 8, 9]);
    st().toggleService(9);
    st().toggleService(15);
    st().setTutorialSeen(true);
    st().apply({ theme: "dark" });
    expect(st()).toMatchObject({
      theme: "dark",
      autoplay: false,
      sound: true,
      services: [8, 15],
      tutorialSeen: true,
    });
    useAuth.getState().set({ uid: "u", displayName: null, email: null, photoURL: null });
    useAuth.getState().setAvailable(true);
    expect(useAuth.getState()).toMatchObject({ ready: true, available: true });
    vi.useFakeTimers();
    useUi.getState().showToast("Hi");
    expect(useUi.getState().toast).toBe("Hi");
    vi.advanceTimersByTime(3000);
    expect(useUi.getState().toast).toBeNull();
    useUi.getState().showToast("Again");
    useUi.getState().clearToast();
    expect(useUi.getState().toast).toBeNull();
    useUi.getState().openSignIn("save");
    expect(useUi.getState()).toMatchObject({ signInOpen: true, signInReason: "save" });
    useUi.getState().closeSignIn();
    expect(useUi.getState().signInOpen).toBe(false);
  });
});
