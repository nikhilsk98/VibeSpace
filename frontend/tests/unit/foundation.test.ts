import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, createApiClient } from "@/api/client";
import { authErrorText, noAuth } from "@/lib/auth";
import {
  clock,
  initials,
  movieIdOf,
  genreLabel,
  moviePath,
  providerChips,
  providerName,
  runtimeText,
  shortDate,
  yearAvailability,
} from "@/lib/format";
import { feelingLabel, moodLabel, moodsText } from "@/lib/moods";
import { EmbedPlayer, HANDSHAKE_MS, NOCOOKIE, loadYouTube, youtubeWatchUrl } from "@/lib/youtube";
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
    expect(paths).toContain("GET /api/providers");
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
  it("title-cases catalog genres", () => {
    expect(genreLabel("comedy")).toBe("Comedy");
    expect(genreLabel("science fiction")).toBe("Science Fiction");
    expect(genreLabel("tv movie")).toBe("TV Movie");
    expect(genreLabel("Drama")).toBe("Drama");
  });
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

  it("uses a test's fake player when one is installed, else the embed player", async () => {
    delete window.YT;
    expect((await loadYouTube()).Player).toBe(EmbedPlayer);
    const fake = {
      Player: vi.fn() as never,
      PlayerState: { ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3, CUED: 5 },
    };
    window.YT = fake;
    await expect(loadYouTube()).resolves.toBe(fake);
    delete window.YT;
  });
});

describe("EmbedPlayer (youtube-nocookie over postMessage)", () => {
  function setup(key = "abc") {
    const host = document.createElement("div");
    const mount = document.createElement("div");
    host.appendChild(mount);
    document.body.appendChild(host);
    const events = { onReady: vi.fn(), onStateChange: vi.fn(), onError: vi.fn() };
    const player = new EmbedPlayer(mount, {
      host: NOCOOKIE,
      videoId: key,
      playerVars: { autoplay: 1, mute: 1, start: 12 },
      events,
    });
    const frame = host.querySelector("iframe") as HTMLIFrameElement;
    const win = frame.contentWindow as Window;
    const posted: Record<string, unknown>[] = [];
    const control = new Set(["addEventListener", "unloadModule"]);
    const commands = () => posted.filter((m) => m.event === "command" && !control.has(m.func as string));
    win.postMessage = vi.fn((m: string) => posted.push(JSON.parse(m) as Record<string, unknown>)) as never;
    const send = (data: unknown, origin = NOCOOKIE, source: Window | null = win) =>
      window.dispatchEvent(new MessageEvent("message", { data, origin, source }));
    return { player, frame, events, posted, send, host, commands };
  }

  it("mounts a nocookie embed with the JS API on and the player vars", () => {
    const { frame, player, host } = setup("a b");
    const url = new URL(frame.src);
    expect(url.origin).toBe(NOCOOKIE);
    expect(url.pathname).toBe("/embed/a%20b");
    expect(url.searchParams.get("enablejsapi")).toBe("1");
    expect(url.searchParams.get("start")).toBe("12");
    expect(url.searchParams.get("origin")).toBe(window.location.origin);
    expect(frame.title).toBe("YouTube video player");
    expect(frame.tabIndex).toBe(-1);
    expect(player.getCurrentTime()).toBe(12);
    player.destroy();
    expect(host.querySelector("iframe")).toBeNull();
  });

  it("says hello until the embed answers, queues commands until ready, then follows its events", () => {
    vi.useFakeTimers();
    const { frame, player, events, posted, send, commands } = setup();
    player.playVideo();
    frame.dispatchEvent(new Event("load"));
    vi.advanceTimersByTime(600);
    expect(posted.filter((m) => m.event === "listening").length).toBeGreaterThanOrEqual(3);
    expect(posted.some((m) => m.event === "command")).toBe(false);
    send(JSON.stringify({ event: "initialDelivery", info: { currentTime: 3, muted: true } }));
    send(JSON.stringify({ event: "onReady" }));
    send(JSON.stringify({ event: "onReady" }));
    expect(events.onReady).toHaveBeenCalledTimes(1);
    expect(commands().map((m) => m.func)).toEqual(["playVideo"]);
    expect(posted.filter((m) => m.func === "addEventListener").map((m) => m.args)).toEqual([
      ["onStateChange"],
      ["onError"],
    ]);
    const before = posted.length;
    vi.advanceTimersByTime(1000);
    expect(posted.length).toBe(before);
    send(JSON.stringify({ event: "onStateChange", info: 1 }));
    expect(events.onStateChange).toHaveBeenCalledWith(expect.objectContaining({ data: 1, target: player }));
    expect(posted.some((m) => m.func === "unloadModule")).toBe(true); // no captions over the card
    send({ event: "infoDelivery", info: { currentTime: 20.5, muted: false, playerState: 1 } });
    expect(events.onStateChange).toHaveBeenCalledTimes(1);
    send({ event: "infoDelivery", info: { playerState: 2 } });
    expect(events.onStateChange).toHaveBeenLastCalledWith(expect.objectContaining({ data: 2 }));
    send({ event: "onStateChange", info: 1 });
    expect(player.getCurrentTime()).toBe(20.5);
    expect(player.isMuted()).toBe(false);
    player.mute();
    expect(player.isMuted()).toBe(true);
    player.unMute();
    player.seekTo(12, true);
    player.pauseVideo();
    player.stopVideo();
    expect(commands().map((m) => [m.func, m.args])).toEqual([
      ["playVideo", []],
      ["mute", []],
      ["unMute", []],
      ["seekTo", [12, true]],
      ["pauseVideo", []],
      ["stopVideo", []],
    ]);
    vi.advanceTimersByTime(HANDSHAKE_MS);
    expect(events.onError).not.toHaveBeenCalled();
    player.destroy();
    player.playVideo();
    send(JSON.stringify({ event: "onStateChange", info: 2 }));
    expect(events.onStateChange).toHaveBeenCalledTimes(3);
  });

  it("ignores other origins, other frames and garbage", () => {
    const { events, send, player } = setup();
    send(JSON.stringify({ event: "onReady" }), "https://evil.example");
    send(JSON.stringify({ event: "onReady" }), NOCOOKIE, window);
    send("not json");
    send(JSON.stringify({ nothing: 1 }));
    send(JSON.stringify({ event: "onStateChange", info: "x" }));
    expect(events.onReady).not.toHaveBeenCalled();
    expect(events.onStateChange).not.toHaveBeenCalled();
    player.destroy();
  });

  it("reports an unplayable video and an embed that never answers", () => {
    vi.useFakeTimers();
    const a = setup("broken");
    a.send(JSON.stringify({ event: "onError", info: 150 }));
    expect(a.events.onError).toHaveBeenCalledWith(expect.objectContaining({ data: 150 }));
    a.player.destroy();
    const b = setup();
    vi.advanceTimersByTime(HANDSHAKE_MS + 1);
    expect(b.events.onError).toHaveBeenCalledWith(expect.objectContaining({ data: 0 }));
    b.player.destroy();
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
