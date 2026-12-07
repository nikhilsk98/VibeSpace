import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AvailabilityLine } from "@/components/AvailabilityLine";
import { LAPTOP, REDUCED_MOTION } from "@/hooks/useMedia";
import { shownPercent } from "@/lib/percent";
import { shareLink, shareToast } from "@/lib/share";
import Match from "@/pages/Match";
import { useAuth } from "@/store/auth";
import { freshSession, sessionState, useSession } from "@/store/session";
import { useUi } from "@/store/ui";
import { at, card, fakeApi, matchResult, renderAt } from "./fixtures";
import { media } from "./setup";

beforeEach(() => {
  media.add(REDUCED_MOTION);
  useSession.setState({ ...freshSession(), moods: ["hyped", "inspired"] });
  useAuth.setState({ user: null });
});
afterEach(() => {
  vi.unstubAllGlobals();
  Object.defineProperty(navigator, "share", { value: undefined, configurable: true });
});

function page(api = fakeApi()) {
  return renderAt(
    null,
    "/match",
    [
      at("/match", <Match />),
      at("/swipe", <p>deck</p>),
      at("/movie/:idSlug", <p>details</p>),
      at("/mood", <p>mood</p>),
      at("/", <p>home</p>),
    ],
    api,
  );
}

describe("Match", () => {
  it("asks for the match, shows mood + movie + score, why and where, and keeps it for the session", async () => {
    const { api } = page();
    expect(await screen.findByRole("img", { name: "92% match" })).toHaveTextContent("92%");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("It's a movie match");
    expect(screen.getByTestId("match-reveal")).toHaveTextContent("Your moodHyped + Inspired");
    expect(screen.getByRole("link", { name: /^Movie 1 .*details$/ })).toHaveAttribute(
      "href",
      "/movie/1-movie-1-2001",
    );
    expect(screen.getByText("Hopeful, high-energy and full of heart.")).toBeInTheDocument();
    expect(screen.getByText("Netflix ✓")).toHaveStyle({ fontWeight: "700" });
    expect(screen.getByRole("link", { name: "Not sure? Watch the full trailer" })).toHaveAttribute(
      "href",
      "https://www.youtube.com/watch?v=yt1",
    );
    expect(api.match).toHaveBeenCalledWith(expect.objectContaining({ moods: ["hyped", "inspired"] }));
    expect(useSession.getState().match).toMatchObject({ moods: ["hyped", "inspired"], likes: 0 });
    expect(api.addMatch).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(await screen.findByText("deck")).toBeInTheDocument();
  });

  it("asks if you'll watch it: yes, then a new round with the same mood keeps tonight's match", async () => {
    const s = useSession.getState();
    s.swipe(card(1), "like", 0);
    s.swipe(card(4), "pass", 1);
    s.swipe(card(3), "seen", 2);
    const before = s.sessionId;
    page();
    await screen.findByRole("img", { name: "92% match" });
    expect(screen.getByRole("heading", { name: "Will you watch it tonight?" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Yes, let's watch it" }));
    expect(screen.getByRole("status")).toHaveTextContent("Enjoy Movie 1! It's saved in Matches.");
    expect(screen.getByRole("heading", { name: "What next?" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Keep swiping same mood" }));
    expect(await screen.findByText("deck")).toBeInTheDocument();
    const after = useSession.getState();
    expect(after.swipes.map((r) => r.id)).toEqual([3]); // seen-it answers stay
    expect(after.earlier).toEqual([1, 4]);
    expect(after.moods).toEqual(["hyped", "inspired"]);
    expect(after.match?.result.movie.id).toBe(1);
    expect(after.sessionId).not.toBe(before);
    // earlier rounds travel as `exclude` (the API's `earlier` is only a deprecated alias for old clients)
    const body = sessionState(after, []);
    expect(body.exclude).toEqual([1, 4]);
    expect(body).not.toHaveProperty("earlier");
  });

  it("not this one: the other two top picks, one can be picked instead; or a different mood", async () => {
    useSession.getState().swipe(card(1), "like", 0);
    page();
    await screen.findByRole("img", { name: "92% match" });
    fireEvent.click(screen.getByRole("button", { name: "Show me other picks" }));
    const picks = screen.getByRole("region", { name: "Tonight's other top picks" });
    expect(
      within(picks)
        .getAllByRole("listitem")
        .map((li) => li.textContent),
    ).toEqual([expect.stringContaining("Movie 21"), expect.stringContaining("Movie 22")]);
    expect(screen.getByRole("heading", { name: "None of these?" })).toBeInTheDocument();
    fireEvent.click(within(picks).getByRole("button", { name: "Watch this one: Movie 22" }));
    expect(screen.getByRole("status")).toHaveTextContent("Enjoy Movie 22! It's saved in Matches.");
    const match = useSession.getState().match?.result;
    expect(match?.movie.id).toBe(22);
    expect(match?.runners_up.map((c) => c.id)).toEqual([1, 21, 23]);
    fireEvent.click(screen.getByRole("button", { name: "Different mood pick again" }));
    expect(await screen.findByText("mood")).toBeInTheDocument();
    expect(useSession.getState().moods).toEqual(["hyped", "inspired"]);
  });

  it("shows the live % recomputed at reveal, not the lower % the card was dealt with, on every screen after", async () => {
    // dealt at 40% before any likes; the session's likes pulled it to 92% by the reveal (the "why" explains that)
    const s = useSession.getState();
    s.swipe(card(1, { match_percent: 40 }), "like", 0);
    s.swipe(card(21, { match_percent: 35 }), "like", 1);
    useAuth.setState({ user: { uid: "u1" } as never });
    const api = fakeApi();
    vi.mocked(api.match).mockResolvedValue({
      ...matchResult(),
      runners_up: [card(21, { match_percent: 71 }), card(22), card(23)],
    });
    page(api);
    expect(await screen.findByRole("img", { name: "92% match" })).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "40% match" })).toBeNull();
    await waitFor(() =>
      expect(api.addMatch).toHaveBeenCalledWith(expect.objectContaining({ match_percent: 92 })),
    );
    fireEvent.click(screen.getByRole("button", { name: "Show me other picks" }));
    const picks = screen.getByRole("region", { name: "Tonight's other top picks" });
    expect(within(picks).getAllByRole("listitem")[0]).toHaveTextContent("71%");
    // from now on the match's number everywhere is the revealed one, also after a new round drops the swipes
    expect(shownPercent(1, 0)).toBe(92);
    expect(shownPercent(21, 0)).toBe(71);
    useSession.getState().newRound();
    expect(useSession.getState().match?.result.match_percent).toBe(92);
    expect(shownPercent(1, 0)).toBe(92);
  });

  it("done for tonight ends the round and goes home", async () => {
    page();
    await screen.findByRole("img", { name: "92% match" });
    fireEvent.click(screen.getByRole("button", { name: "Yes, let's watch it" }));
    fireEvent.click(screen.getByRole("button", { name: "Done for tonight end the session" }));
    expect(await screen.findByText("home")).toBeInTheDocument();
    expect(useUi.getState().toast).toBe("Enjoy the movie! Tonight's match is in Matches.");
  });

  it("highlights where to watch on a phone too, with no Replay the reveal", async () => {
    media.delete(REDUCED_MOTION);
    page();
    const card6 = await screen.findByRole("region", { name: "Where to watch" });
    expect(
      within(card6)
        .getAllByRole("listitem")
        .map((li) => li.textContent),
    ).toEqual(["Netflix (your service)", "Max"]);
    expect(card6).toHaveTextContent("On Netflix ✓ and Max");
    expect(screen.queryByRole("button", { name: "Replay the reveal" })).toBeNull();
  });

  it("reuses tonight's match until there are new likes", async () => {
    useSession.setState({ match: { result: matchResult(5), moods: ["hyped", "inspired"], at: 1, likes: 0 } });
    const { api } = page();
    expect(await screen.findByText("Movie 5")).toBeInTheDocument();
    expect(api.match).not.toHaveBeenCalled();
  });

  it("saves the match for a signed-in person and links to the details without a trailer", async () => {
    useAuth.setState({ user: { uid: "u", displayName: null, email: null, photoURL: null } });
    const api = fakeApi();
    vi.mocked(api.match).mockResolvedValue({ ...matchResult(2), movie: card(2) });
    page(api);
    expect(await screen.findByRole("link", { name: /^Movie 2 .*details$/ })).toHaveAttribute(
      "href",
      "/movie/2-movie-2-2001",
    );
    expect(screen.queryByRole("link", { name: /Watch the full trailer/ })).toBeNull();
    await waitFor(() =>
      expect(api.addMatch).toHaveBeenCalledWith({
        movie_id: 2,
        moods: ["hyped", "inspired"],
        feeling: null,
        match_percent: 92,
      }),
    );
  });

  it("shares with the native sheet on a phone", async () => {
    const share = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "share", { value: share, configurable: true });
    const { api } = page();
    await screen.findByRole("img", { name: "92% match" });
    fireEvent.click(screen.getByRole("button", { name: "Share match" }));
    await waitFor(() =>
      expect(share).toHaveBeenCalledWith({
        title: "Movie 1 on VibeSpace",
        text: "My movie match tonight: Movie 1 (92%).",
        url: "https://vibespace.test/s/abc",
      }),
    );
    expect(api.share).toHaveBeenCalledWith({ movie_id: 1, moods: ["hyped", "inspired"], match_percent: 92 });
  });

  it("on a laptop, highlights where to watch and leaves out Replay the reveal", async () => {
    media.add(LAPTOP);
    media.delete(REDUCED_MOTION);
    page();
    const card6 = await screen.findByRole("region", { name: "Where to watch" });
    expect(
      within(card6)
        .getAllByRole("listitem")
        .map((li) => li.textContent),
    ).toEqual(["Netflix (your service)", "Max"]);
    expect(card6).toHaveTextContent("On Netflix ✓ and Max");
    expect(screen.queryByRole("button", { name: "Replay the reveal" })).toBeNull();
  });

  it("on a laptop, shows the rental services when it isn't streaming", async () => {
    media.add(LAPTOP);
    const api = fakeApi();
    const rentOnly = matchResult();
    rentOnly.movie = { ...rentOnly.movie, providers: { ...rentOnly.movie.providers, stream: [] } };
    rentOnly.availability_text = "Rent it on Apple TV";
    vi.mocked(api.match).mockResolvedValue(rentOnly);
    page(api);
    const card6 = await screen.findByRole("region", { name: "Where to watch" });
    expect(
      within(card6)
        .getAllByRole("listitem")
        .map((li) => li.textContent),
    ).toEqual(["Apple TV"]);
    expect(card6).toHaveTextContent("Rent it on Apple TV");
  });

  it("copies the link on a laptop, and says so", async () => {
    media.add(LAPTOP);
    const writeText = vi.fn(async () => undefined);
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    page();
    await screen.findByRole("img", { name: "92% match" });
    fireEvent.click(screen.getByRole("button", { name: "Share match" }));
    await waitFor(() => expect(useUi.getState().toast).toBe("Link copied"));
    expect(writeText).toHaveBeenCalledWith(
      "My movie match tonight: Movie 1 (92%). https://vibespace.test/s/abc",
    );
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(await screen.findByText("deck")).toBeInTheDocument();
  });

  it("says when sharing fails", async () => {
    const api = fakeApi();
    vi.mocked(api.share).mockRejectedValue(new Error("down"));
    page(api);
    await screen.findByRole("img", { name: "92% match" });
    fireEvent.click(screen.getByRole("button", { name: "Share match" }));
    await waitFor(() => expect(useUi.getState().toast).toBe("Couldn't share. Try again."));
  });

  it("shows an error with retry", async () => {
    const api = fakeApi();
    vi.mocked(api.match).mockRejectedValue(new Error("down"));
    page(api);
    expect(await screen.findByRole("alert", undefined, { timeout: 3000 })).toHaveTextContent(
      "We couldn't find your match",
    );
  });

  it("counts the score up when motion is allowed", async () => {
    media.delete(REDUCED_MOTION);
    page();
    const pill = await screen.findByRole("img", { name: "92% match" });
    await waitFor(() => expect(pill).toHaveTextContent("92%"), { timeout: 3000 });
  });
});

describe("share helpers", () => {
  it("falls back to the clipboard, reports cancel and failure", async () => {
    const abort = vi.fn(async () => {
      throw Object.assign(new Error("x"), { name: "AbortError" });
    });
    Object.defineProperty(navigator, "share", { value: abort, configurable: true });
    expect(await shareLink({ title: "t", text: "x", url: "u" }, true)).toBe("cancelled");
    vi.stubGlobal("navigator", {
      clipboard: { writeText: vi.fn(async () => Promise.reject(new Error("no"))) },
    });
    expect(await shareLink({ title: "t", text: "x", url: "u" }, false)).toBe("failed");
    expect(shareToast("failed")).toMatch(/Couldn't/);
    expect(shareToast("shared")).toBeNull();
  });
});

describe("AvailabilityLine", () => {
  it("is plain text when none of the services are the person's", () => {
    const movie = card(4);
    movie.providers.stream = movie.providers.stream.map((p) => ({ ...p, is_user_service: false }));
    const { container } = render(<AvailabilityLine result={{ availability_text: "On Netflix", movie }} />);
    expect(container.innerHTML).toBe("On Netflix");
  });
});
