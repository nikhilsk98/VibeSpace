import { fireEvent, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { toggleMood } from "@/lib/moods";
import Mood from "@/pages/Mood";
import { freshSession, sameMoods, useSession } from "@/store/session";
import { useUi } from "@/store/ui";
import { LAPTOP } from "@/hooks/useMedia";
import { card, renderAt } from "./fixtures";
import { media } from "./setup";

beforeEach(() => useSession.setState(freshSession()));

describe("toggleMood", () => {
  it("adds, removes, and does not add a 4th (nothing is dropped)", () => {
    expect(toggleMood([], "hyped")).toEqual(["hyped"]);
    expect(toggleMood(["hyped", "cozy"], "hyped")).toEqual(["cozy"]);
    expect(toggleMood(["hyped", "cozy", "scared"], "in_love")).toEqual(["hyped", "cozy", "scared"]);
    expect(toggleMood(["hyped", "cozy", "scared"], "cozy")).toEqual(["hyped", "scared"]);
  });
});

describe("Mood check", () => {
  it("has the question, 8 moods and a disabled Start until one is picked", () => {
    renderAt(<Mood />, "/mood");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("How do you want to feel tonight?");
    expect(screen.getByRole("group", { name: "Moods" }).querySelectorAll("button")).toHaveLength(8);
    expect(screen.getByRole("button", { name: "Start swiping" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Hyped" }));
    expect(screen.getByRole("button", { name: "Hyped" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Start swiping" })).toBeEnabled();
    expect(useSession.getState().moods).toEqual(["hyped"]);
  });

  it("keeps at most 3 moods: a 4th is not added, and the hint says to remove one first", () => {
    renderAt(<Mood />, "/mood");
    const hint = document.getElementById("mood-hint") as HTMLElement;
    expect(hint).toHaveAttribute("role", "status");
    expect(hint).toHaveTextContent("Pick up to 3.");
    for (const name of ["Hyped", "Cozy", "Scared"]) fireEvent.click(screen.getByRole("button", { name }));
    expect(hint).toHaveTextContent("3 of 3 picked. Tap one to remove it.");
    const inLove = screen.getByRole("button", { name: "In love" });
    expect(inLove).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("button", { name: "Hyped" })).not.toHaveAttribute("aria-disabled");
    fireEvent.click(inLove);
    expect(useSession.getState().moods).toEqual(["hyped", "cozy", "scared"]);
    expect(inLove).toHaveAttribute("aria-pressed", "false");
    expect(hint).toHaveTextContent("You can pick up to 3. Tap one of your moods to remove it first.");
    // remove one, then the 4th can go in
    fireEvent.click(screen.getByRole("button", { name: "Hyped" }));
    expect(hint).toHaveTextContent("Pick up to 3.");
    expect(inLove).not.toHaveAttribute("aria-disabled");
    fireEvent.click(inLove);
    expect(useSession.getState().moods).toEqual(["cozy", "scared", "in_love"]);
  });

  it("opens the optional feeling row, single select, and clears it when closed", () => {
    renderAt(<Mood />, "/mood");
    const toggle = screen.getByRole("button", { name: "+ Add how you feel right now (optional)" });
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveTextContent("Right now I feel (optional)");
    fireEvent.click(screen.getByRole("button", { name: "Drained" }));
    fireEvent.click(screen.getByRole("button", { name: "Bored" }));
    expect(useSession.getState().feeling).toBe("bored");
    expect(screen.getByRole("button", { name: "Drained" })).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(toggle);
    expect(useSession.getState().feeling).toBeNull();
    expect(screen.queryByRole("group", { name: "Right now I feel" })).toBeNull();
  });

  it("Start swiping goes to the deck", () => {
    useSession.setState({ moods: ["cozy"] });
    renderAt(<Mood />, "/mood");
    fireEvent.click(screen.getByRole("button", { name: "Start swiping" }));
    expect(screen.getByTestId("location")).toHaveTextContent("/swipe");
  });

  it("changing the mood after swiping starts tonight over", () => {
    useSession.setState({ moods: ["hyped", "laughing"], feeling: "bored" });
    const { swipe, rateSeen } = useSession.getState();
    swipe(card(1), "like", 0);
    swipe(card(2), "seen", 1);
    rateSeen(2, "loved");
    const before = useSession.getState().sessionId;
    renderAt(<Mood />, "/mood");
    fireEvent.click(screen.getByRole("button", { name: "Scared" }));
    const s = useSession.getState();
    expect(s.moods).toEqual(["hyped", "laughing", "scared"]);
    expect(s.swipes).toEqual([]);
    expect(s.seen).toEqual([]);
    expect(s.match).toBeNull();
    expect(s.feeling).toBe("bored");
    expect(s.sessionId).not.toBe(before);
    expect(useUi.getState().toast).toMatch(/fresh deck/);
  });

  it("picking the same moods again keeps tonight's swipes", () => {
    useSession.setState({ moods: ["cozy"] });
    useSession.getState().swipe(card(1), "like", 0);
    useSession.getState().setMoods(["cozy"]);
    expect(useSession.getState().swipes).toHaveLength(1);
    expect(sameMoods(["cozy", "scared"], ["scared", "cozy"])).toBe(true);
    expect(sameMoods(["cozy"], ["scared"])).toBe(false);
  });
});

describe("Mood check on a laptop", () => {
  it("uses the laptop header with the Swipe tab active", () => {
    media.add(LAPTOP);
    useSession.setState({ feeling: "stressed" });
    renderAt(<Mood />, "/mood");
    expect(screen.getByRole("link", { name: "Swipe" })).toHaveClass("active");
    expect(screen.getByRole("group", { name: "Right now I feel" })).toBeInTheDocument();
  });
});
