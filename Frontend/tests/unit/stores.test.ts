import { beforeEach, describe, expect, it, vi } from "vitest";
import { useAuthStore } from "@/store/auth";
import { useDeckStore } from "@/store/deck";
import { applyTheme, useThemeStore } from "@/store/theme";
import { card } from "./fixtures";

describe("deck store", () => {
  beforeEach(() => useDeckStore.setState({ decks: {} }));

  it("swipes optimistically and skips swiped cards in the next batch", () => {
    const s = useDeckStore.getState();
    s.setCards("d", [card(1), card(2), card(3)]);
    expect(s.swipeTop("d", "like")?.movie_id).toBe(1);
    useDeckStore.getState().receiveNext("d", [card(1), card(4), card(2)]);
    const deck = useDeckStore.getState().decks.d;
    expect(deck?.queue.map((c) => c.movie_id)).toEqual([2, 4]);
    useDeckStore.getState().receiveNext("fresh", [card(5)]);
    expect(useDeckStore.getState().decks.fresh?.queue.map((c) => c.movie_id)).toEqual([5]);
    expect(deck?.swiped).toEqual([{ movieId: 1, action: "like" }]);
  });

  it("returns undefined on an empty deck and undoes a failed swipe", () => {
    const s = useDeckStore.getState();
    expect(s.swipeTop("none", "skip")).toBeUndefined();
    s.setCards("d", [card(1), card(2)]);
    const top = s.swipeTop("d", "skip");
    if (!top) throw new Error("expected a swiped card");
    useDeckStore.getState().undo("d", top);
    expect(useDeckStore.getState().decks.d?.queue.map((c) => c.movie_id)).toEqual([1, 2]);
    expect(useDeckStore.getState().decks.d?.swiped).toEqual([]);
    useDeckStore.getState().undo("other", card(9));
    expect(useDeckStore.getState().decks.other?.queue).toHaveLength(1);
  });
});

describe("auth store", () => {
  it("tracks sign-in state", () => {
    useAuthStore.getState().setUser({ uid: "u", displayName: null, email: null, photoURL: null });
    expect(useAuthStore.getState().status).toBe("signed-in");
    useAuthStore.getState().setUser(null);
    expect(useAuthStore.getState().status).toBe("signed-out");
  });
});

describe("theme", () => {
  it("applies dark, light and system themes", () => {
    applyTheme("dark");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    applyTheme("light");
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    const mm = vi.spyOn(window, "matchMedia").mockReturnValue({ matches: true } as MediaQueryList);
    applyTheme("system");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    mm.mockRestore();
    useThemeStore.getState().setTheme("dark");
    expect(useThemeStore.getState().theme).toBe("dark");
  });
});
