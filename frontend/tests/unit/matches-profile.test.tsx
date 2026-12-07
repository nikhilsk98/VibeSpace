import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SeenSheet } from "@/components/SeenSheet";
import { LAPTOP } from "@/hooks/useMedia";
import Matches from "@/pages/Matches";
import Profile from "@/pages/Profile";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { useDeck } from "@/store/deck";
import { freshSession, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";
import { at, card, fakeApi, fakeAuth, matchResult, renderAt } from "./fixtures";
import { media } from "./setup";

const ALEX = { uid: "u1", displayName: "Alex", email: "alex@example.com", photoURL: null };

beforeEach(() => {
  useSession.setState({ ...freshSession(), moods: ["hyped", "inspired"] });
  useAuth.setState({ user: null });
  useSettings.setState({ services: [], theme: "dark", autoplay: true, sound: false });
  useUi.setState({ signInOpen: false, seenCard: null, toast: null });
});

describe("Matches", () => {
  it("guest, empty: asks to start swiping and shows the guest banner", () => {
    renderAt(<Matches />, "/matches");
    expect(screen.getByRole("heading", { level: 1, name: "Matches" })).toBeInTheDocument();
    expect(screen.getByText("Nothing yet tonight")).toBeInTheDocument();
    // through the mood check (the last mood stays picked), not straight to the deck
    expect(screen.getByRole("link", { name: "Start swiping" })).toHaveAttribute("href", "/mood");
    fireEvent.click(
      within(screen.getByText(/You're in guest mode/).parentElement as HTMLElement).getByRole("button"),
    );
    expect(useUi.getState().signInOpen).toBe(true);
  });

  it("Tonight: the pinned match, liked and super-liked, and seen movies to rate", () => {
    const s = useSession.getState();
    s.swipe(card(1), "like", 0);
    s.swipe(card(2, { match_percent: 40 }), "superlike", 1);
    s.swipe(card(3), "seen", 2);
    s.setMatch({
      result: { ...matchResult(5), runners_up: [card(2, { match_percent: 63 }), card(21)] },
      moods: ["hyped", "inspired"],
      at: 1,
      likes: 2,
    });
    renderAt(
      <>
        <Matches />
        <SeenSheet />
      </>,
      "/matches",
    );
    const pin = screen.getByText("TONIGHT'S MATCH").closest("a");
    expect(pin).toHaveAttribute("href", "/movie/5-movie-5-2001");
    expect(pin).toHaveTextContent("Hyped + Inspired · Netflix ✓92%");
    const lists = screen.getAllByRole("list");
    // runners-up under the pinned match, marked when they were liked tonight
    expect(screen.getByRole("heading", { name: "Runners-up" })).toBeInTheDocument();
    const runners = within(lists[0] as HTMLElement).getAllByRole("listitem");
    expect(runners.map((li) => li.textContent)).toEqual([
      expect.stringContaining("Movie 2"),
      expect.stringContaining("Movie 21"),
    ]);
    expect(runners[0]).toHaveTextContent("Super liked");
    expect(runners[1]).not.toHaveTextContent(/liked/i);
    // the other likes, without repeating the match or its runners-up (Movie 2 is a runner-up)
    expect(screen.getByRole("heading", { name: "Also liked tonight" })).toBeInTheDocument();
    const likedRows = within(lists[1] as HTMLElement).getAllByRole("listitem");
    expect(likedRows.map((li) => li.textContent)).toEqual([expect.stringContaining("Movie 1")]);
    expect(lists[1]).toHaveTextContent("2001 · Netflix ✓");
    // tonight's match and runners-up show the live % they were revealed with (63), as the match screen did, not
    // the 40% the card was dealt with; other likes keep the % their card showed
    const pct = (li: Element) => li.querySelector("em")?.textContent;
    expect(pct(runners[0] as Element)).toBe("63%");
    expect(pct(likedRows[0] as Element)).toBe(`${card(1).match_percent}%`);
    fireEvent.click(screen.getByRole("button", { name: "Rate" }));
    fireEvent.click(screen.getByRole("button", { name: "Loved it" }));
    expect(useSession.getState().seen).toEqual([{ id: 3, rating: "loved" }]);
    expect(screen.queryByRole("button", { name: "Rate" })).toBeNull();
  });

  it("Tonight without a match lists every like under You liked tonight", () => {
    const s = useSession.getState();
    s.swipe(card(1), "like", 0);
    s.swipe(card(2), "superlike", 1);
    renderAt(<Matches />, "/matches");
    expect(screen.getByRole("heading", { name: "You liked tonight" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Runners-up" })).toBeNull();
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
  });

  it("Tonight hides the liked list when the match and runners-up already show every like", () => {
    const s = useSession.getState();
    s.swipe(card(5), "like", 0);
    s.swipe(card(2), "like", 1);
    s.setMatch({
      result: { ...matchResult(5), runners_up: [card(2)] },
      moods: ["hyped"],
      at: 1,
      likes: 2,
    });
    renderAt(<Matches />, "/matches");
    expect(screen.getByRole("heading", { name: "Runners-up" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /liked tonight/ })).toBeNull();
  });

  it("Saved as a guest asks to sign in; arrow keys move between the tabs", () => {
    renderAt(<Matches />, "/matches");
    const tonight = screen.getByRole("tab", { name: "Tonight" });
    fireEvent.keyDown(tonight, { key: "ArrowRight" });
    expect(screen.getByRole("tab", { name: "Saved" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "Saved" })).toHaveFocus();
    expect(screen.getByRole("tabpanel")).toHaveTextContent("Nothing saved in guest mode");
    expect(screen.queryByText(/You're in guest mode/)).toBeNull();
    fireEvent.click(within(screen.getByRole("tabpanel")).getByRole("button", { name: "Sign in" }));
    expect(useUi.getState().signInOpen).toBe(true);
    fireEvent.keyDown(screen.getByRole("tab", { name: "Saved" }), { key: "ArrowLeft" });
    expect(screen.getByRole("tab", { name: "Tonight" })).toHaveAttribute("aria-selected", "true");
  });

  it("Saved when signed in: saved for later and past matches", async () => {
    useAuth.setState({ user: ALEX });
    const api = fakeApi();
    vi.mocked(api.saved).mockResolvedValue({
      items: [
        { movie: card(7), source: "superlike", saved_at: "2026-12-01T00:00:00Z" },
        { movie: card(8), source: "manual", saved_at: "2026-12-01T00:00:00Z" },
      ],
    });
    vi.mocked(api.history).mockResolvedValue({
      items: [
        {
          id: "m1",
          matched_at: "2026-12-02T20:00:00",
          moods: ["cozy"],
          feeling: null,
          movie: card(9),
          match_percent: 91,
        },
      ],
    });
    renderAt(<Matches />, "/matches", undefined, api);
    fireEvent.click(screen.getByRole("tab", { name: "Saved" }));
    expect(await screen.findByText("Saved for later")).toBeInTheDocument();
    expect(screen.getByText("Past matches")).toBeInTheDocument();
    expect(screen.getByText("Dec 2 · Cozy")).toBeInTheDocument();
    expect(screen.getAllByText("Super liked")).toHaveLength(1);
  });

  it("Saved when signed in: empty and error states", async () => {
    useAuth.setState({ user: ALEX });
    const api = fakeApi();
    vi.mocked(api.saved).mockResolvedValue({ items: [] });
    vi.mocked(api.history).mockResolvedValue({ items: [] });
    const { unmount } = renderAt(<Matches />, "/matches", undefined, api);
    fireEvent.click(screen.getByRole("tab", { name: "Saved" }));
    expect(await screen.findByText("Nothing saved yet")).toBeInTheDocument();
    unmount();
    const failing = fakeApi();
    vi.mocked(failing.history).mockRejectedValue(new Error("down"));
    renderAt(<Matches />, "/matches", undefined, failing);
    fireEvent.click(screen.getByRole("tab", { name: "Saved" }));
    expect(await screen.findByRole("alert", undefined, { timeout: 3000 })).toHaveTextContent(
      "Something went wrong",
    );
  });

  it("uses the laptop header layout", () => {
    media.add(LAPTOP);
    renderAt(<Matches />, "/matches");
    for (const link of screen.getAllByRole("link", { name: "Matches" })) expect(link).toHaveClass("active");
  });
});

describe("Profile", () => {
  it("guest: the card, theme, services (first 8, then all), trailers and account", async () => {
    const api = fakeApi();
    vi.mocked(api.services).mockResolvedValue({
      providers: Array.from({ length: 10 }, (_, i) => ({
        id: i + 1,
        name: `Service ${i + 1}`,
        short_name: "",
        logo_url: "",
      })),
      attribution: "JustWatch",
    });
    renderAt(<Profile />, "/profile", undefined, api);
    expect(screen.getByText("Nothing is saved after you leave")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Light" }));
    expect(useSettings.getState().theme).toBe("light");
    const group = await screen.findByRole("group", { name: "My streaming services" });
    expect(within(group).getAllByRole("button")).toHaveLength(8);
    fireEvent.click(screen.getByRole("button", { name: "Show all 10 services" }));
    fireEvent.click(within(group).getByRole("button", { name: "Service 10" }));
    expect(useSettings.getState().services).toEqual([10]);
    fireEvent.click(screen.getByRole("button", { name: "Show fewer" }));
    expect(within(group).getAllByRole("button")).toHaveLength(9);
    fireEvent.click(screen.getByRole("switch", { name: "Play trailers automatically" }));
    fireEvent.click(screen.getByRole("switch", { name: "Start with sound on" }));
    expect(useSettings.getState()).toMatchObject({ autoplay: false, sound: true });
    expect(api.updateMe).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Sign out" })).toBeNull();
    fireEvent.click(
      within(document.querySelector(".prof") as HTMLElement).getByRole("button", { name: "Sign in" }),
    );
    expect(useUi.getState().signInOpen).toBe(true);
  });

  it("guest: clears tonight after confirming, and explains how it works", () => {
    useSession.getState().swipe(card(1), "like", 0);
    useDeck.setState({ cards: [card(2)], key: "k" });
    renderAt(<Profile />, "/profile");
    fireEvent.click(screen.getByRole("button", { name: /Clear tonight's swipes/ }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(useSession.getState().swipes).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: /Clear tonight's swipes/ }));
    fireEvent.click(screen.getByRole("button", { name: "Clear tonight" }));
    expect(useSession.getState().swipes).toHaveLength(0);
    expect(useSession.getState().moods).toEqual(["hyped", "inspired"]);
    expect(useUi.getState().toast).toBe("Tonight's swipes are cleared");
    fireEvent.click(screen.getByRole("button", { name: /How VibeSpace works/ }));
    const how = screen.getByRole("dialog", { name: "How VibeSpace works" });
    expect(how).toHaveTextContent("Pick a mood");
    expect(how).toHaveTextContent("Streaming availability by JustWatch");
    fireEvent.click(screen.getByRole("button", { name: "Got it" }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("Show the tutorial again: back to the deck with the tutorial, or to the mood check first", () => {
    useSettings.setState({ tutorialSeen: true });
    renderAt(null, "/profile", [
      at("/profile", <Profile />),
      at("/swipe", <p>deck</p>),
      at("/mood", <p>mood check</p>),
    ]);
    fireEvent.click(screen.getByRole("button", { name: /How VibeSpace works/ }));
    fireEvent.click(screen.getByRole("button", { name: "Show the tutorial again" }));
    expect(useSettings.getState().tutorialSeen).toBe(false);
    expect(screen.getByText("deck")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).toBeNull();

    useSession.setState({ moods: [] });
    useSettings.setState({ tutorialSeen: true });
    renderAt(null, "/profile", [at("/profile", <Profile />), at("/mood", <p>mood check</p>)]);
    fireEvent.click(screen.getAllByRole("button", { name: /How VibeSpace works/ }).at(-1) as HTMLElement);
    fireEvent.click(screen.getByRole("button", { name: "Show the tutorial again" }));
    expect(screen.getByText("mood check")).toBeInTheDocument();
  });

  it("signed in: name and email, settings saved to the account, reset taste and sign out", async () => {
    useAuth.setState({ user: ALEX });
    const api = fakeApi();
    const auth = fakeAuth();
    setServices({ auth });
    vi.mocked(api.services).mockResolvedValue({
      providers: [{ id: 8, name: "Netflix", short_name: "Netflix", logo_url: "" }],
      attribution: "JustWatch",
    });
    renderAt(<Profile />, "/profile", undefined, api);
    expect(screen.getByText("alex@example.com")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Light" }));
    expect(api.updateMe).toHaveBeenCalledWith({ theme: "light" });
    fireEvent.click(await screen.findByRole("button", { name: "Netflix" }));
    expect(api.updateMe).toHaveBeenCalledWith({ services: [8] });
    fireEvent.click(screen.getByRole("switch", { name: "Start with sound on" }));
    expect(api.updateMe).toHaveBeenCalledWith({ trailer_sound: true });
    fireEvent.click(screen.getByRole("switch", { name: "Play trailers automatically" }));
    expect(api.updateMe).toHaveBeenCalledWith({ trailer_autoplay: false });
    fireEvent.click(screen.getByRole("button", { name: /Reset my taste/ }));
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Reset my taste" }));
    await waitFor(() => expect(api.resetTaste).toHaveBeenCalled());
    expect(useUi.getState().toast).toBe("Your taste is reset. Swipe to start fresh.");
    fireEvent.click(screen.getByRole("button", { name: /Sign out/ }));
    await waitFor(() => expect(auth.signOut).toHaveBeenCalled());
  });

  it("signed in: says so when the account cannot be updated or reset", async () => {
    useAuth.setState({ user: { ...ALEX, displayName: null } });
    const api = fakeApi();
    vi.mocked(api.updateMe).mockRejectedValue(new Error("down"));
    vi.mocked(api.resetTaste).mockRejectedValue(new Error("down"));
    vi.mocked(api.services).mockRejectedValue(new Error("down"));
    media.add(LAPTOP);
    renderAt(<Profile />, "/profile", undefined, api);
    expect(screen.getByText("alex")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Light" }));
    await waitFor(() => expect(useUi.getState().toast).toMatch(/kept on this device/));
    fireEvent.click(screen.getByRole("button", { name: /Reset my taste/ }));
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Reset my taste" }));
    await waitFor(() => expect(useUi.getState().toast).toBe("Couldn't reset. Try again."));
    expect(
      await screen.findByText(/couldn't load the services/, undefined, { timeout: 3000 }),
    ).toBeInTheDocument();
    act(() => fireEvent.click(screen.getByRole("button", { name: "Try again" })));
  });
});
