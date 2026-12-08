import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@/api/client";
import { LAPTOP, REDUCED_MOTION } from "@/hooks/useMedia";
import { useSwipeController } from "@/hooks/useSwipe";
import { serverMeter } from "@/lib/meter";
import Details from "@/pages/Details";
import { useAuth } from "@/store/auth";
import { useDeck } from "@/store/deck";
import { freshSession, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";
import { at, card, details, fakeApi, fakeMeter, renderAt } from "./fixtures";
import { media } from "./setup";

beforeEach(() => {
  media.add(REDUCED_MOTION);
  useSession.setState({ ...freshSession(), moods: ["hyped"] });
  useSettings.setState({ services: [8], autoplay: true, sound: false });
  useAuth.setState({ user: null });
  useUi.setState({ signInOpen: false, seenCard: null, toast: null });
});
afterEach(() => {
  Object.defineProperty(navigator, "share", { value: undefined, configurable: true });
});

function page(
  path: string | { pathname: string; state?: unknown } = "/movie/1-movie-1-2001",
  api = fakeApi(),
) {
  return renderAt(
    null,
    path,
    [at("/movie/:idSlug", <Details />), at("/swipe", <p>deck</p>), at("/mood", <p>mood</p>)],
    api,
  );
}

describe("Details", () => {
  it("shows the hero, actions, ratings, why, story, cast, where to watch, more like this and facts", async () => {
    const { api } = page();
    expect(await screen.findByRole("heading", { level: 1, name: "Movie 1" })).toBeInTheDocument();
    expect(api.movie).toHaveBeenCalledWith(
      "1-movie-1-2001",
      expect.objectContaining({ moods: ["hyped"], services: [8] }),
    );
    const hero = screen.getByTestId("hero");
    expect(hero).toHaveTextContent("DramaSportPG");
    expect(hero).toHaveTextContent("20011h 58mJohn G. Avildsen");
    expect(screen.getByRole("link", { name: "Watch full trailer" })).toHaveAttribute(
      "href",
      "https://www.youtube.com/watch?v=yt1",
    );
    const tiles = [...document.querySelectorAll(".rt")].map((t) => t.textContent);
    expect(tiles).toEqual([expect.stringMatching(/^Your match\d+%$/), "IMDb8.1/10", "TMDB7.8/10"]);
    expect(screen.getByText("Hopeful and full of heart.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Movie 3" })).toHaveAttribute("href", "/movie/3");
    expect(screen.getByText("The full story of movie 1.")).toBeInTheDocument();
    expect(screen.getByText("Directed by").parentElement).toHaveTextContent("John G. Avildsen");
    const cast = screen.getByRole("region", { name: "Cast" });
    expect(cast).toHaveAttribute("tabindex", "0"); // scrolls sideways: reachable by keyboard
    expect(within(cast).getByRole("list")).toHaveTextContent("Sylvester StalloneRocky");
    expect(screen.getByRole("list", { name: "Stream on" })).toHaveTextContent("Netflix (your service)");
    expect(screen.getAllByRole("link", { name: /Movie 1[1-4]/ })).toHaveLength(4);
    expect(screen.getByLabelText("Tags")).toHaveTextContent("BoxingUnderdog");
    expect(screen.getByText("Rated PG")).toBeInTheDocument();
    // reduced motion: the preview waits for a tap
    fireEvent.click(screen.getByRole("button", { name: "Play the trailer preview" }));
    expect(await screen.findByTestId("preview")).toHaveAttribute("data-state", "loading");
  });

  it("Seen it opens the question, + Save asks a guest to sign in", async () => {
    page();
    await screen.findByRole("heading", { level: 1 });
    fireEvent.click(screen.getByRole("button", { name: "Seen it" }));
    expect(useUi.getState().seenCard?.id).toBe(1);
    fireEvent.click(screen.getByRole("button", { name: "+ Save" }));
    expect(useUi.getState()).toMatchObject({
      signInOpen: true,
      signInReason: "Sign in to save movies for later.",
    });
  });

  it("saves and unsaves for a signed-in person", async () => {
    useAuth.setState({ user: { uid: "u", displayName: null, email: null, photoURL: null } });
    const api = fakeApi();
    let saved = false;
    vi.mocked(api.saved).mockImplementation(async () => ({
      items: saved ? [{ movie: card(1), source: "manual" as const, saved_at: "2026-12-01T00:00:00Z" }] : [],
    }));
    vi.mocked(api.save).mockImplementation(async () => {
      saved = true;
      return { movie: details(1), source: "save", saved_at: "2026-12-01T00:00:00Z" } as never;
    });
    vi.mocked(api.unsave).mockImplementation(async () => {
      saved = false;
    });
    page(undefined, api);
    fireEvent.click(await screen.findByRole("button", { name: "+ Save" }));
    expect(await screen.findByRole("button", { name: "Saved ✓" })).toHaveAttribute("aria-pressed", "true");
    expect(api.save).toHaveBeenCalledWith(1);
    expect(useUi.getState().toast).toBe("Saved for later");
    fireEvent.click(screen.getByRole("button", { name: "Saved ✓" }));
    expect(await screen.findByRole("button", { name: "+ Save" })).toBeInTheDocument();
    expect(api.unsave).toHaveBeenCalledWith(1);
  });

  it("opened from a watch party: no Seen it and no Swipe more like (they act on the solo night)", async () => {
    page({ pathname: "/movie/1-movie-1-2001", state: { fromParty: "ABCD" } });
    expect(await screen.findByRole("heading", { level: 1, name: "Movie 1" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Seen it" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Swipe more like Movie 1" })).toBeNull();
    expect(screen.getAllByRole("button", { name: /Save/ }).length).toBeGreaterThan(0);
  });

  it("Swipe more like this seeds the deck", async () => {
    page();
    fireEvent.click(await screen.findByRole("button", { name: "Swipe more like Movie 1" }));
    expect(await screen.findByText("deck")).toBeInTheDocument();
    expect(useSession.getState()).toMatchObject({ seedMovieId: 1, seedTitle: "Movie 1" });
  });

  it("without a mood, asks only for services and sends the seed to the mood check", async () => {
    useSession.setState({ moods: [] });
    const { api } = page();
    fireEvent.click(await screen.findByRole("button", { name: "Swipe more like Movie 1" }));
    expect(await screen.findByText("mood")).toBeInTheDocument();
    expect(api.movie).toHaveBeenCalledWith("1-movie-1-2001", { services: [8] });
  });

  it("handles missing ratings, credits, providers and a movie without a trailer", async () => {
    const api = fakeApi();
    vi.mocked(api.movie).mockResolvedValue(
      details(2, {
        ratings: { match_percent: 70, imdb: null, tmdb: null },
        director: null,
        writers: [],
        cast_full: [],
        providers: { stream: [], rent: [], buy: [], attribution: "JustWatch" },
        more_like_this: [],
        keywords: [],
        why: { text: "Because.", related_titles: [], tags: [], basis: "Based on your mood" },
        overview: "",
        facts: { certification: null, language: "", runtime_text: null, release_year: null },
      }),
    );
    page("/movie/2", api);
    expect(await screen.findByRole("heading", { level: 1, name: "Movie 2" })).toBeInTheDocument();
    expect([...document.querySelectorAll(".rt")].map((t) => t.textContent)).toEqual([
      "Your match70%",
      "IMDb–not rated",
      "TMDB–not rated",
    ]);
    expect(screen.getByText(/Not available to stream, rent or buy/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Watch full trailer" })).toBeNull();
    expect(screen.queryByText("Directed by")).toBeNull();
    expect(screen.getByText("Intro of movie 2.")).toBeInTheDocument();
  });

  it("says when the movie does not exist, and offers a retry for other errors", async () => {
    const api = fakeApi();
    vi.mocked(api.movie).mockRejectedValue(new ApiError(404, "not_found", "No such movie"));
    page("/movie/999", api);
    expect(await screen.findByText("We couldn't find that movie")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Back to swiping" })).toHaveAttribute("href", "/swipe");
  });

  it("offers a retry for other errors", async () => {
    const api = fakeApi();
    vi.mocked(api.movie).mockRejectedValue(new ApiError(503, "unavailable", "down"));
    page("/movie/5", api);
    expect(await screen.findByText("Something went wrong", undefined, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });

  it("an invalid path is a missing movie", async () => {
    page("/movie/not-a-number");
    expect(await screen.findByText("We couldn't find that movie")).toBeInTheDocument();
  });

  it("closes back to the deck and shares from the slim header", async () => {
    const share = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "share", { value: share, configurable: true });
    page();
    await screen.findByRole("heading", { level: 1 });
    const sticky = document.querySelector(".dsticky");
    expect(sticky).toHaveAttribute("aria-hidden", "true");
    fireEvent.click(sticky?.querySelector('[aria-label="Share"]') as HTMLElement);
    await waitFor(() => expect(share).toHaveBeenCalled());
    fireEvent.click(screen.getAllByRole("button", { name: "Close" })[0] as HTMLElement);
    expect(await screen.findByText("deck")).toBeInTheDocument();
  });

  describe("opened from the deck's top card", () => {
    const fromDeck = { pathname: "/movie/1-movie-1-2001", state: { fromDeck: true } };
    beforeEach(() => {
      useDeck.setState({ cards: [card(1), card(3)], loading: false, error: null, exhausted: false });
    });

    it("on a laptop, Pass / Super like / Like / Seen it swipe the card and go back to the deck", async () => {
      media.add(LAPTOP);
      const { api } = page(fromDeck);
      const group = await screen.findByRole("group", { name: "Swipe this movie" });
      expect(
        within(group)
          .getAllByRole("button")
          .map((b) => b.textContent),
      ).toEqual(["Pass", "Super like", "Like", "Seen it"]);
      fireEvent.click(within(group).getByRole("button", { name: "Like" }));
      expect(useSession.getState().swipes).toMatchObject([{ id: 1, action: "like" }]);
      expect(api.event).toHaveBeenCalledWith(expect.objectContaining({ movie_id: 1, action: "like" }));
      expect(useUi.getState().toast).toBe("Liked Movie 1");
      expect(await screen.findByText("deck")).toBeInTheDocument();
    });

    it("a like here that makes the meter ready still reveals the match once back on the deck", async () => {
      // regression: the details page closes before the refill brings the API's meter; the deck reveals instead
      media.add(LAPTOP);
      const likes = Array.from({ length: 18 }, (_, i) => ({
        id: 200 + i,
        action: "like" as const,
        at: 1,
        card: card(200 + i),
        position: i,
      }));
      useSession.setState({ swipes: likes, autoRevealed: false });
      // a newer API: the deck already holds its meter (72%, not ready yet)
      useDeck.setState({ meter: serverMeter(fakeMeter({ liked: likes.map((l) => l.id) })) });
      // the recommendations answer arrives after the details page has closed, as on a real network
      const slow = fakeApi();
      const quick = slow.recommendations;
      slow.recommendations = vi.fn(async (body) => {
        await new Promise((r) => setTimeout(r, 50));
        return quick(body);
      });
      function Deck() {
        useSwipeController();
        return <p>deck</p>;
      }
      renderAt(
        null,
        fromDeck,
        [at("/movie/:idSlug", <Details />), at("/swipe", <Deck />), at("/match", <p>match</p>)],
        slow,
      );
      const group = await screen.findByRole("group", { name: "Swipe this movie" });
      fireEvent.click(within(group).getByRole("button", { name: "Like" })); // 19 likes x4 = 76%: ready
      expect(await screen.findByText("match")).toBeInTheDocument();
      expect(useSession.getState().autoRevealed).toBe(true);
    });

    it("on a laptop, ← passes and → likes", async () => {
      media.add(LAPTOP);
      page(fromDeck);
      await screen.findByRole("group", { name: "Swipe this movie" });
      expect(screen.queryByText("Pass", { selector: ".keys2 *" })).toBeNull();
      fireEvent.keyDown(window, { key: "ArrowLeft" });
      expect(useSession.getState().swipes).toMatchObject([{ id: 1, action: "pass" }]);
      expect(useUi.getState().toast).toBe("Passed Movie 1");
      expect(await screen.findByText("deck")).toBeInTheDocument();
    });

    it("Seen it swipes the card down and asks how it was", async () => {
      media.add(LAPTOP);
      page(fromDeck);
      const group = await screen.findByRole("group", { name: "Swipe this movie" });
      fireEvent.click(within(group).getByRole("button", { name: "Seen it" }));
      expect(useSession.getState().swipes).toMatchObject([{ id: 1, action: "seen" }]);
      expect(useUi.getState().seenCard?.id).toBe(1);
      expect(useUi.getState().toast).toBeNull();
    });

    it("has no swipe actions when the movie is not the deck's top card", async () => {
      media.add(LAPTOP);
      useDeck.setState({ cards: [card(3)] });
      page(fromDeck);
      await screen.findByRole("heading", { level: 1 });
      expect(screen.queryByRole("group", { name: "Swipe this movie" })).toBeNull();
      fireEvent.keyDown(window, { key: "ArrowRight" });
      expect(useSession.getState().swipes).toEqual([]);
    });

    it("on a phone, the four choices sit in a bar at the bottom; Save stays with the trailer", async () => {
      const { api } = page(fromDeck);
      const bar = await screen.findByRole("group", { name: "Swipe this movie" });
      expect(bar).toHaveClass("dbar");
      expect(
        within(bar)
          .getAllByRole("button")
          .map((b) => b.textContent),
      ).toEqual(["Pass", "Super like", "Like", "Seen it"]);
      // Seen it is only in the bar (no second one next to Save)
      expect(screen.getAllByRole("button", { name: "Seen it" })).toHaveLength(1);
      expect(screen.getByRole("button", { name: "+ Save" })).toBeInTheDocument();
      fireEvent.click(within(bar).getByRole("button", { name: "Super like" }));
      expect(useSession.getState().swipes).toMatchObject([{ id: 1, action: "superlike" }]);
      expect(api.event).toHaveBeenCalledWith(expect.objectContaining({ movie_id: 1, action: "superlike" }));
      expect(useUi.getState().toast).toBe("Super liked Movie 1");
      expect(await screen.findByText("deck")).toBeInTheDocument();
    });

    it("on a phone opened from somewhere else: no bar, Save and Seen it as before", async () => {
      page();
      await screen.findByRole("heading", { level: 1 });
      expect(screen.queryByRole("group", { name: "Swipe this movie" })).toBeNull();
      expect(screen.getByRole("button", { name: "Seen it" })).toBeInTheDocument();
    });

    it("has no swipe actions when opened from somewhere else", async () => {
      media.add(LAPTOP);
      page();
      await screen.findByRole("heading", { level: 1 });
      expect(screen.queryByRole("group", { name: "Swipe this movie" })).toBeNull();
      expect(screen.getByRole("button", { name: "Seen it" })).toBeInTheDocument();
    });
  });

  it("shows the % the movie's card showed tonight, not a re-scored one", async () => {
    useSession.getState().swipe(card(1, { match_percent: 40 }), "like", 0);
    page();
    await screen.findByRole("heading", { level: 1 });
    expect(screen.getByText("Your match").closest(".rt")).toHaveTextContent("Your match40%");
  });

  it("uses two columns, header share and close on a laptop", async () => {
    media.add(LAPTOP);
    const api = fakeApi();
    vi.mocked(api.share).mockRejectedValue(new Error("down"));
    page(undefined, api);
    await screen.findByRole("heading", { level: 1 });
    expect(document.querySelector(".ldet")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Share" }));
    await waitFor(() => expect(useUi.getState().toast).toBe("Couldn't share. Try again."));
    expect(document.title).toBe("Movie 1 · VibeSpace");
  });
});
