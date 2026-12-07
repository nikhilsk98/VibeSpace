import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { castLine, dirOf } from "@/lib/swipe";
import { flush, pendingSwipes, queueSwipe, resetSwipeSync, unqueueSwipe } from "@/lib/swipeSync";
import * as preload from "@/pages/preload";
import Swipe from "@/pages/Swipe";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { popTop, refill, retry, useDeck } from "@/store/deck";
import { freshSession, useSession } from "@/store/session";
import { useUi } from "@/store/ui";
import { LAPTOP, REDUCED_MOTION } from "@/hooks/useMedia";
import { useSettings } from "@/store/settings";
import { at, card, fakeApi, renderAt } from "./fixtures";
import { media } from "./setup";

function resetDeck() {
  useDeck.setState({ key: "", cards: [], loading: false, error: null, exhausted: false, generation: 0 });
}

beforeEach(() => {
  resetDeck();
  resetSwipeSync();
  useSession.setState({ ...freshSession(), moods: ["hyped", "inspired"] });
  useAuth.setState({ user: null, available: true });
  useSettings.setState({ services: [], tutorialSeen: true });
});

describe("swipe helpers", () => {
  it("maps drags to directions and shortens the cast", () => {
    expect(dirOf(120, 10)).toBe("r");
    expect(dirOf(-120, 30)).toBe("l");
    expect(dirOf(5, -120)).toBe("u");
    expect(dirOf(5, 120)).toBe("d");
    expect(castLine({ cast: [{ name: "A", photo_url: null }] })).toBe("A");
    expect(
      castLine({
        cast: ["A", "B", "C", "D"].map((name) => ({ name, photo_url: null })),
      }),
    ).toBe("A, B +2");
  });
});

describe("deck store", () => {
  it("fills, tops up below the low-water mark, and sends the queued ids", async () => {
    const api = fakeApi();
    setServices({ api });
    await refill();
    expect(useDeck.getState().cards).toHaveLength(6);
    await refill();
    expect(api.recommendations).toHaveBeenCalledTimes(1);
    for (const c of useDeck.getState().cards.slice(0, 4)) popTop(c.id);
    await refill();
    expect(api.recommendations).toHaveBeenCalledTimes(2);
    const body = vi.mocked(api.recommendations).mock.calls[1]?.[0];
    expect(body?.queued).toHaveLength(2);
    expect(body?.moods).toEqual(["hyped", "inspired"]);
  });

  it("re-ranks behind the next card and drops stale responses", async () => {
    const api = fakeApi();
    setServices({ api });
    await refill();
    const keep = useDeck.getState().cards[0];
    const first = refill({ rerank: true, keep: 1 });
    const second = refill({ rerank: true, keep: 1 });
    await Promise.all([first, second]);
    const cards = useDeck.getState().cards;
    expect(cards[0]).toEqual(keep);
    expect(cards).toHaveLength(7);
  });

  it("starts over when the mood changes, and shows an error with retry", async () => {
    const api = fakeApi();
    setServices({ api });
    await refill();
    useSession.setState({ moods: ["cozy"] });
    vi.mocked(api.recommendations).mockRejectedValueOnce(new Error("down"));
    await refill();
    expect(useDeck.getState().cards).toHaveLength(0);
    expect(useDeck.getState().error).toMatch(/couldn't load/);
    await retry();
    expect(useDeck.getState().cards).toHaveLength(6);
  });

  it("keeps the queue for the tab: a reload shows the same top card, never one already swiped", async () => {
    const api = fakeApi();
    setServices({ api });
    await refill();
    const [first, second] = useDeck.getState().cards;
    // a reload: the in-memory deck is gone, the tab's copy comes back
    const saved = sessionStorage.getItem("vibespace-deck");
    resetDeck();
    sessionStorage.setItem("vibespace-deck", saved as string);
    await useDeck.persist.rehydrate();
    expect(useDeck.getState().cards[0]?.id).toBe(first?.id);
    await refill();
    expect(api.recommendations).toHaveBeenCalledTimes(1);
    // the top card was swiped in another tab: it does not come back
    useSession.getState().swipe(first as NonNullable<typeof first>, "like", 0);
    sessionStorage.setItem("vibespace-deck", saved as string);
    await useDeck.persist.rehydrate();
    expect(useDeck.getState().cards[0]?.id).toBe(second?.id);
  });

  it("keeps the deck when the same services arrive in another order", async () => {
    const api = fakeApi();
    setServices({ api });
    useSettings.setState({ services: [8, 15] });
    await refill();
    useSettings.setState({ services: [15, 8] });
    await refill();
    expect(api.recommendations).toHaveBeenCalledTimes(1);
    expect(useDeck.getState().cards).toHaveLength(6);
  });
});

describe("signed-in swipe sync", () => {
  it("holds back the newest swipe so undo needs no server call", async () => {
    const api = fakeApi();
    setServices({ api });
    queueSwipe({ movie_id: 1, action: "like" }, ["hyped"], null);
    expect(api.swipes).not.toHaveBeenCalled();
    queueSwipe({ movie_id: 2, action: "pass" }, ["hyped"], "drained");
    await flush(1);
    expect(api.swipes).toHaveBeenCalledWith({
      swipes: [{ movie_id: 1, action: "like" }],
      guest_sync: false,
      moods: ["hyped"],
      feeling: "drained",
    });
    expect(unqueueSwipe(2)).toBe(true);
    expect(unqueueSwipe(1)).toBe(false);
    expect(pendingSwipes()).toHaveLength(0);
  });

  it("keeps the swipes when sending fails", async () => {
    const api = fakeApi();
    vi.mocked(api.swipes).mockRejectedValueOnce(new Error("offline"));
    setServices({ api });
    queueSwipe({ movie_id: 1, action: "like" }, [], null);
    await flush(0);
    expect(pendingSwipes()).toEqual([{ movie_id: 1, action: "like" }]);
  });
});

describe("Swipe page", () => {
  function page(api = fakeApi()) {
    return renderAt(
      null,
      "/swipe",
      [
        at("/swipe", <Swipe />),
        at("/mood", <p>mood</p>),
        at("/match", <p>match</p>),
        at("/movie/:idSlug", <p>details</p>),
      ],
      api,
    );
  }

  it("loads the match and details routes while the deck is open", async () => {
    const spy = vi.spyOn(preload, "preloadDeckRoutes");
    page();
    await screen.findByTestId("top-card");
    await waitFor(() => expect(spy).toHaveBeenCalledTimes(1));
    spy.mockRestore();
    const [match, details] = await Promise.all([import("@/pages/Match"), import("@/pages/Details")]);
    await expect(preload.preloadDeckRoutes()).resolves.toEqual([match, details]);
  });

  it("waits for an idle browser before loading, and can be cancelled", () => {
    vi.useFakeTimers();
    const task = vi.fn();
    const idle = window.requestIdleCallback;
    try {
      Object.assign(window, { requestIdleCallback: undefined });
      preload.whenIdle(task)();
      vi.runAllTimers();
      expect(task).not.toHaveBeenCalled();
      preload.whenIdle(task);
      vi.runAllTimers();
      expect(task).toHaveBeenCalledTimes(1);
      const request = vi.fn(() => 7);
      const cancel = vi.fn();
      Object.assign(window, { requestIdleCallback: request, cancelIdleCallback: cancel });
      preload.whenIdle(task)();
      expect(request).toHaveBeenCalledWith(task, { timeout: 2000 });
      expect(cancel).toHaveBeenCalledWith(7);
    } finally {
      Object.assign(window, { requestIdleCallback: idle });
      vi.useRealTimers();
    }
  });

  it("goes back to the mood check without a mood", () => {
    useSession.setState({ moods: [] });
    page();
    expect(screen.getByText("mood")).toBeInTheDocument();
  });

  it("shows the top card with its match, tags, cast and where to watch", async () => {
    page();
    const top = await screen.findByTestId("top-card");
    expect(top).toHaveAccessibleName(/Movie \d+, \d+% match/);
    expect(top).toHaveTextContent("Uplifting");
    expect(top).toHaveTextContent("Sylvester Stallone, Talia Shire");
    expect(top).toHaveTextContent("Where to watch");
    expect(screen.getByRole("link", { name: /^Hyped \+ Inspired Change mood$/ })).toHaveAttribute(
      "href",
      "/mood",
    );
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

  it("likes with the button, logs the event, fills the meter and can undo", async () => {
    const { api } = page();
    const top = await screen.findByTestId("top-card");
    const id = Number(top.dataset.movieId);
    expect(screen.getByRole("link", { name: "Shortlist, no movies" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Like" }));
    await waitFor(() => expect(useSession.getState().swipes).toHaveLength(1));
    expect(useSession.getState().swipes[0]).toMatchObject({ id, action: "like", position: 0 });
    expect(api.event).toHaveBeenCalledWith(
      expect.objectContaining({ movie_id: id, action: "like", position: 0 }),
    );
    // the meter comes from the API: it fills once the re-ranked batch for this like arrives
    expect(
      await screen.findByRole("button", { name: /^Match 4%, open the match meter$/ }),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Shortlist, 1 movie" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("top-card").dataset.movieId).not.toBe(String(id)));
    fireEvent.click(screen.getByRole("button", { name: "Like" }));
    await waitFor(() => expect(useSession.getState().swipes).toHaveLength(2));
    expect(screen.getByRole("link", { name: "Shortlist, 2 movies" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(useSession.getState().swipes).toHaveLength(0);
    expect(screen.getByTestId("top-card").dataset.movieId).toBe(String(id));
  });

  it("arrow keys swipe; down opens the seen-it question; Enter opens the details", async () => {
    page();
    await screen.findByTestId("top-card");
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    await waitFor(() => expect(useSession.getState().swipes.at(-1)?.action).toBe("pass"));
    fireEvent.keyDown(window, { key: "ArrowUp" });
    await waitFor(() => expect(useSession.getState().swipes.at(-1)?.action).toBe("superlike"));
    fireEvent.keyDown(window, { key: "ArrowDown" });
    await waitFor(() => expect(useSession.getState().swipes.at(-1)?.action).toBe("seen"));
    expect(useUi.getState().seenCard?.id).toBe(useSession.getState().swipes.at(-1)?.id);
    useUi.getState().openSeen(null);
    fireEvent.keyDown(document.body, { key: "Enter" });
    expect(await screen.findByText("details")).toBeInTheDocument();
  });

  it("drags past the threshold to swipe, and a tap opens the details", async () => {
    page();
    const top = await screen.findByTestId("top-card");
    fireEvent.pointerDown(top, { button: 0, clientX: 100, clientY: 100, pointerId: 1 });
    fireEvent.pointerMove(top, { clientX: 160, clientY: 110, pointerId: 1 });
    expect(top.style.transform).toContain("translate(60px, 10px)");
    fireEvent.pointerUp(top, { clientX: 260, clientY: 110, pointerId: 1 });
    await waitFor(() => expect(useSession.getState().swipes.at(-1)?.action).toBe("like"));
    const next = await screen.findByTestId("top-card");
    fireEvent.pointerDown(next, { button: 0, clientX: 100, clientY: 100, pointerId: 2 });
    fireEvent.pointerUp(next, { clientX: 102, clientY: 101, pointerId: 2 });
    expect(await screen.findByText("details")).toBeInTheDocument();
  });

  it("reveals the match automatically at 75%", async () => {
    const swipes = Array.from({ length: 9 }, (_, i) => ({
      id: 900 + i,
      action: "superlike" as const,
      at: 0,
      card: card(900 + i),
      position: i,
    }));
    useSession.setState({ swipes });
    page();
    await screen.findByTestId("top-card");
    fireEvent.click(screen.getByRole("button", { name: "Like" }));
    expect(await screen.findByText("match")).toBeInTheDocument();
    expect(useSession.getState().autoRevealed).toBe(true);
  });

  it("the meter sheet reveals now or keeps swiping", async () => {
    page();
    await screen.findByTestId("top-card");
    fireEvent.click(screen.getByRole("button", { name: /^Match 0%, open the match meter$/ }));
    expect(screen.getByRole("dialog", { name: "Match meter" })).toHaveTextContent("Your match is 0% ready");
    fireEvent.click(screen.getByRole("button", { name: "Keep swiping" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /open the match meter/ }));
    fireEvent.click(screen.getByRole("button", { name: "Reveal my match now" }));
    expect(await screen.findByText("match")).toBeInTheDocument();
  });

  it("syncs swipes when signed in", async () => {
    useAuth.setState({ user: { uid: "u1", email: null, displayName: null, photoURL: null } as never });
    const { api } = page();
    await screen.findByTestId("top-card");
    act(() => {
      fireEvent.keyDown(window, { key: "ArrowRight" });
    });
    await waitFor(() => expect(useSession.getState().swipes).toHaveLength(1));
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    await waitFor(() => expect(api.swipes).toHaveBeenCalledTimes(1));
  });

  it("shows an error with retry when the deck cannot load", async () => {
    const api = fakeApi();
    vi.mocked(api.recommendations).mockRejectedValue(new Error("down"));
    page(api);
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong");
  });
});

describe("Swipe page on a laptop", () => {
  it("shows the mood and services panels, the liked list and the meter panel", async () => {
    media.add(LAPTOP);
    media.add(REDUCED_MOTION);
    useSession.setState({ feeling: "drained" });
    useSettings.setState({ services: [8] });
    const api = fakeApi();
    vi.mocked(api.services).mockResolvedValue({
      providers: [{ id: 8, name: "Netflix", short_name: "Netflix", logo_url: "" }],
      attribution: "JustWatch",
    });
    renderAt(null, "/swipe", [at("/swipe", <Swipe />), at("/match", <p>match</p>)], api);
    await screen.findByTestId("top-card");
    expect(screen.getByRole("region", { name: "Your mood" })).toHaveTextContent("Right now: drained");
    await waitFor(() =>
      expect(screen.getByRole("region", { name: "Your services" }).querySelector(".mine")).toHaveTextContent(
        "Netflix",
      ),
    );
    expect(screen.getByRole("region", { name: "You liked tonight" })).toHaveTextContent(
      "Movies you like show up here.",
    );
    const reveal = screen.getByRole("button", { name: "Reveal my match now" });
    expect(reveal).toBeDisabled();
    fireEvent.keyDown(window, { key: "ArrowUp" });
    fireEvent.keyDown(window, { key: "ArrowRight" });
    await waitFor(() => expect(useSession.getState().swipes).toHaveLength(2));
    const liked = screen.getByRole("region", { name: "You liked tonight" });
    expect(liked.querySelectorAll("a.it")).toHaveLength(2);
    expect(liked).toHaveTextContent("Super liked");
    await waitFor(() =>
      expect(screen.getByRole("progressbar", { name: "Match meter" })).toHaveAttribute("aria-valuenow", "12"),
    );
    fireEvent.click(reveal);
    expect(await screen.findByText("match")).toBeInTheDocument();
  });

  it("offers another mood when the deck runs out", async () => {
    media.add(LAPTOP);
    const api = fakeApi();
    vi.mocked(api.recommendations).mockResolvedValue({
      cards: [],
      meter: {
        percent: 0,
        ready: false,
        lead: 0,
        reason: "Like a few movies and the meter starts to fill.",
        components: { fit: 0, consistency: 0, lead: 0 },
      },
    });
    renderAt(<Swipe />, "/swipe", undefined, api);
    expect(await screen.findByText("That's every movie for this mood")).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Change mood" })).toHaveLength(2);
    expect(screen.getByText(/Add yours in/)).toBeInTheDocument();
  });
});
