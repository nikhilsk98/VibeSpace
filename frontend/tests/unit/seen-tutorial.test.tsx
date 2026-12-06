import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SeenSheet } from "@/components/SeenSheet";
import { Tutorial } from "@/components/Tutorial";
import { LAPTOP, REDUCED_MOTION } from "@/hooks/useMedia";
import Swipe from "@/pages/Swipe";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { useDeck } from "@/store/deck";
import { freshSession, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";
import { card, fakeApi, renderAt } from "./fixtures";
import { media } from "./setup";

beforeEach(() => {
  useSession.setState({ ...freshSession(), moods: ["cozy"] });
  useAuth.setState({ user: null });
  useUi.setState({ seenCard: null, toast: null });
  useDeck.setState({ key: "", cards: [card(7), card(8)], loading: false, error: null, exhausted: false });
});
afterEach(() => vi.useRealTimers());

describe("SeenSheet", () => {
  it("records Loved it, takes the movie off the deck, and says what happens next", () => {
    const api = fakeApi();
    setServices({ api });
    render(<SeenSheet />);
    act(() => useUi.getState().openSeen(card(7)));
    const dialog = screen.getByRole("dialog", { name: "Seen it: Movie 7" });
    expect(dialog).toHaveTextContent("SEEN ITMovie 7How was it?");
    expect(screen.getByRole("button", { name: "Loved it" })).toHaveFocus();
    fireEvent.click(screen.getByRole("button", { name: "Loved it" }));
    expect(useSession.getState().seen).toEqual([{ id: 7, rating: "loved" }]);
    expect(useDeck.getState().cards.map((c) => c.id)).toEqual([8]);
    expect(useUi.getState()).toMatchObject({ seenCard: null, toast: "Loved it. We'll find more like it." });
    expect(api.seen).not.toHaveBeenCalled();
  });

  it("sends Not for me to the account when signed in; Rate later and Escape keep it unrated", () => {
    const api = fakeApi();
    setServices({ api });
    useAuth.setState({ user: { uid: "u", displayName: null, email: null, photoURL: null } });
    render(<SeenSheet />);
    act(() => useUi.getState().openSeen(card(7)));
    fireEvent.click(screen.getByRole("button", { name: "Not for me" }));
    expect(api.seen).toHaveBeenCalledWith(7, "not_for_me");
    expect(useUi.getState().toast).toBe("Got it. We'll steer away from this.");
    act(() => useUi.getState().openSeen(card(8)));
    fireEvent.click(screen.getByRole("button", { name: "Rate later" }));
    expect(api.seen).toHaveBeenLastCalledWith(8, null);
    expect(useUi.getState().toast).toBe("Saved for later. You can rate it from Matches.");
    act(() => useUi.getState().openSeen(card(9)));
    fireEvent.keyDown(document, { key: "Escape" });
    expect(useSession.getState().seen).toContainEqual({ id: 9, rating: null });
    expect(useUi.getState().seenCard).toBeNull();
  });
});

describe("Tutorial", () => {
  it("cycles through the four swipes, and Skip / Start / Escape finish it", () => {
    vi.useFakeTimers();
    const done = vi.fn();
    render(<Tutorial onDone={done} />);
    expect(screen.getByRole("dialog", { name: "How to swipe" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Swipe right to like");
    expect(screen.getByRole("button", { name: "Start swiping" })).toHaveFocus();
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Swipe left to pass");
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Swipe down if you’ve seen it");
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Swipe right to like");
    fireEvent.keyDown(document, { key: "Tab" });
    expect(screen.getByRole("button", { name: "Skip" })).toHaveFocus();
    fireEvent.keyDown(document, { key: "Tab" });
    expect(screen.getByRole("button", { name: "Start swiping" })).toHaveFocus();
    fireEvent.click(screen.getByRole("button", { name: "Skip" }));
    fireEvent.click(screen.getByRole("button", { name: "Start swiping" }));
    fireEvent.keyDown(document, { key: "Escape" });
    expect(done).toHaveBeenCalledTimes(3);
  });

  it("stays still with reduced motion", () => {
    vi.useFakeTimers();
    media.add(REDUCED_MOTION);
    render(<Tutorial onDone={() => undefined} />);
    act(() => {
      vi.advanceTimersByTime(5000);
    });
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Swipe right to like");
  });

  it("on laptops, teaches the arrow keys, dragging and clicking", () => {
    vi.useFakeTimers();
    media.add(LAPTOP);
    render(<Tutorial onDone={() => undefined} />);
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Press → to like");
    expect(
      screen.getByText("Or drag the card right. We'll show you more movies like it."),
    ).toBeInTheDocument();
    expect(screen.getByText("Click a card or press Enter to see its details.")).toBeInTheDocument();
    expect(screen.queryByText(/Tap a card/)).toBeNull();
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Press ← to pass");
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Press ↑ to super like");
  });

  it("shows once on the deck", async () => {
    useSettings.setState({ tutorialSeen: false });
    renderAt(<Swipe />, "/swipe");
    fireEvent.click(await screen.findByRole("button", { name: "Skip" }));
    expect(useSettings.getState().tutorialSeen).toBe(true);
    expect(screen.queryByRole("dialog", { name: "How to swipe" })).toBeNull();
  });
});
