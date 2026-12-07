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
  const heading = () => screen.getByRole("heading", { level: 2 });
  const card = () => screen.getByTestId("tutorial-card");
  /** Drag the demo card by (dx, dy) and let it go. */
  function drag(dx: number, dy: number) {
    const c = card();
    fireEvent.pointerDown(c, { button: 0, pointerId: 1, clientX: 100, clientY: 100 });
    fireEvent.pointerMove(c, { pointerId: 1, clientX: 100 + dx, clientY: 100 + dy });
    fireEvent.pointerUp(c, { pointerId: 1, clientX: 100 + dx, clientY: 100 + dy });
  }
  function fly() {
    act(() => {
      vi.advanceTimersByTime(400);
    });
  }

  it("hands-on: a ghost hand shows the move; the person swipes each way to go on, the wrong way gets a hint", () => {
    vi.useFakeTimers();
    render(<Tutorial onDone={() => undefined} />);
    expect(screen.getByRole("dialog", { name: "How to swipe" })).toBeInTheDocument();
    expect(heading()).toHaveTextContent("Swipe right to like");
    expect(screen.getByText("Your turn: swipe the card right.")).toBeInTheDocument();
    expect(card()).toHaveClass("demo", "r");
    expect(card().querySelector(".tghost:not(.cursor)")).not.toBeNull(); // the finger, not a cursor
    // nothing happens on its own
    act(() => {
      vi.advanceTimersByTime(10_000);
    });
    expect(heading()).toHaveTextContent("Swipe right to like");
    // the wrong way: back to the middle, with a hint
    drag(-120, 0);
    fly();
    expect(heading()).toHaveTextContent("Swipe right to like");
    expect(screen.getByText("Almost! Swipe it right.")).toHaveClass("miss");
    // too short a drag: springs back, still on this step
    drag(20, 0);
    fly();
    expect(heading()).toHaveTextContent("Swipe right to like");
    // while held, the hand steps aside and the card shows its stamp
    const c = card();
    fireEvent.pointerDown(c, { button: 0, pointerId: 1, clientX: 100, clientY: 100 });
    fireEvent.pointerMove(c, { pointerId: 1, clientX: 180, clientY: 100 });
    expect(c.querySelector(".tghost")).toBeNull();
    expect(c).toHaveTextContent("LIKE");
    fireEvent.pointerUp(c, { pointerId: 1, clientX: 180, clientY: 100 });
    fly();
    expect(heading()).toHaveTextContent("Swipe left to pass");
    drag(-120, 0);
    fly();
    expect(heading()).toHaveTextContent("Swipe up to super like");
    drag(0, -120);
    fly();
    expect(heading()).toHaveTextContent("Swipe down if you’ve seen it");
    drag(0, 120);
    fly();
    expect(heading()).toHaveTextContent("You're all set!");
    expect(screen.queryByTestId("tutorial-card")).toBeNull();
  });

  it("Skip / Start swiping / Escape finish it at any time; Tab stays inside", () => {
    const done = vi.fn();
    render(<Tutorial onDone={done} />);
    expect(screen.getByRole("button", { name: "Start swiping" })).toHaveFocus();
    fireEvent.keyDown(document, { key: "Tab" });
    expect(screen.getByRole("button", { name: "Skip" })).toHaveFocus();
    fireEvent.keyDown(document, { key: "Tab" });
    expect(screen.getByRole("button", { name: "Start swiping" })).toHaveFocus();
    fireEvent.click(screen.getByRole("button", { name: "Skip" }));
    fireEvent.click(screen.getByRole("button", { name: "Start swiping" }));
    fireEvent.keyDown(document, { key: "Escape" });
    expect(done).toHaveBeenCalledTimes(3);
  });

  it("with reduced motion: no ghost, no demo movement, the direction is spelled out, and it moves on at once", () => {
    media.add(REDUCED_MOTION);
    render(<Tutorial onDone={() => undefined} />);
    expect(card()).not.toHaveClass("demo");
    expect(card().querySelector(".tghost")).toBeNull();
    expect(card()).toHaveTextContent("→");
    fireEvent.keyDown(document, { key: "ArrowRight" });
    expect(heading()).toHaveTextContent("Swipe left to pass");
  });

  it("on laptops: a mouse cursor and the pulsing arrow key; the arrow keys or a drag go on", () => {
    vi.useFakeTimers();
    media.add(LAPTOP);
    render(<Tutorial onDone={() => undefined} />);
    expect(heading()).toHaveTextContent("Press → to like");
    expect(
      screen.getByText("Or drag the card right. We'll show you more movies like it."),
    ).toBeInTheDocument();
    expect(screen.getByText("Your turn: press → or drag the card right.")).toBeInTheDocument();
    expect(screen.getByText("Click a card or press Enter to see its details.")).toBeInTheDocument();
    expect(screen.queryByText(/Tap a card/)).toBeNull();
    expect(card().querySelector(".tghost.cursor")).not.toBeNull();
    expect(document.querySelector(".tlab.r")).toHaveClass("pulse");
    fireEvent.keyDown(document, { key: "ArrowUp" });
    expect(screen.getByText("Almost! Press → or drag it right.")).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "ArrowRight" });
    fly();
    expect(heading()).toHaveTextContent("Press ← to pass");
    expect(document.querySelector(".tlab.r")).toHaveClass("done");
    drag(-120, 0);
    fly();
    expect(heading()).toHaveTextContent("Press ↑ to super like");
  });

  it("shows once on the deck", async () => {
    useSettings.setState({ tutorialSeen: false });
    renderAt(<Swipe />, "/swipe");
    fireEvent.click(await screen.findByRole("button", { name: "Skip" }));
    expect(useSettings.getState().tutorialSeen).toBe(true);
    expect(screen.queryByRole("dialog", { name: "How to swipe" })).toBeNull();
  });
});
