import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MovieCard } from "@/components/MovieCard";
import { EmptyState, ErrorState, Loading, Skeleton } from "@/components/States";
import { SwipeDeck } from "@/components/SwipeDeck";
import { TasteRadar } from "@/components/TasteRadar";
import { ThemeToggle } from "@/components/ThemeToggle";
import { useThemeStore } from "@/store/theme";
import { card, dna } from "./fixtures";

describe("MovieCard", () => {
  it("shows title, year, genres, why and trailer", () => {
    render(<MovieCard card={card(1, { genres: ["science_fiction"] })} priority />);
    expect(screen.getByRole("heading", { name: /Movie 1/ })).toBeInTheDocument();
    expect(screen.getByText("science fiction")).toBeInTheDocument();
    expect(screen.getByText("Energy")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Watch trailer/ })).toHaveAttribute("rel", "noreferrer noopener");
    expect(screen.getByText("90% match")).toBeInTheDocument();
  });
  it("renders a poster with fixed size, or a placeholder", () => {
    const { rerender } = render(
      <MovieCard card={card(2, { poster_url: "https://img/p.jpg", year: null, trailer_url: null })} />,
    );
    const img = screen.getByRole("img", { name: "Poster of Movie 2" });
    expect(img).toHaveAttribute("width", "342");
    expect(img).toHaveAttribute("loading", "lazy");
    expect(screen.queryByRole("link")).toBeNull();
    rerender(<MovieCard card={card(3)} />);
    expect(screen.queryByRole("img")).toBeNull();
  });
});

describe("SwipeDeck", () => {
  it("swipes with buttons and keys, and ignores keys in inputs", async () => {
    const onSwipe = vi.fn();
    render(
      <>
        <input aria-label="search" />
        <SwipeDeck cards={[card(1), card(2)]} onSwipe={onSwipe} busy />
      </>,
    );
    await userEvent.click(screen.getByRole("button", { name: /Like/ }));
    await userEvent.click(screen.getByRole("button", { name: /Skip/ }));
    await userEvent.click(screen.getByRole("button", { name: /Love/ }));
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(window, { key: "Enter" });
    fireEvent.keyDown(screen.getByLabelText("search"), { key: "ArrowLeft" });
    expect(onSwipe.mock.calls.map((c) => c[0])).toEqual(["like", "skip", "love", "like"]);
    expect(screen.getByText(/updating/)).toBeInTheDocument();
    expect(screen.getByLabelText("Swipe deck")).toHaveAttribute("data-queue", "1,2");
  });
  it("shows an empty state and disables actions", () => {
    const onSwipe = vi.fn();
    render(<SwipeDeck cards={[]} onSwipe={onSwipe} emptyMessage="All done" />);
    expect(screen.getByText("All done")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Like/ })).toBeDisabled();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(onSwipe).not.toHaveBeenCalled();
  });
});

describe("TasteRadar", () => {
  it("draws the radar with an accessible table", () => {
    render(<TasteRadar dna={{ ...dna(0.2), humor: 0.9 }} />);
    expect(screen.getByRole("img", { name: /radar of 12 Movie DNA dimensions/ })).toBeInTheDocument();
    expect(screen.getAllByRole("row")).toHaveLength(12);
    expect(screen.getByText("90%")).toBeInTheDocument();
  });
});

describe("states", () => {
  it("renders loading, error with retry, empty and skeleton", async () => {
    const retry = vi.fn();
    render(
      <>
        <Loading label="Loading moods" />
        <ErrorState error={new Error("boom")} onRetry={retry} />
        <ErrorState error="x" />
        <EmptyState title="Nothing">more</EmptyState>
        <EmptyState title="Bare" />
        <Skeleton />
      </>,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Loading moods");
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalled();
    expect(screen.getByText("boom")).toBeInTheDocument();
    expect(screen.getByText("more")).toBeInTheDocument();
  });
});

describe("ThemeToggle", () => {
  it("cycles system -> dark -> light -> system", async () => {
    useThemeStore.setState({ theme: "system" });
    render(<ThemeToggle />);
    const btn = screen.getByRole("button");
    await userEvent.click(btn);
    expect(useThemeStore.getState().theme).toBe("dark");
    await userEvent.click(btn);
    expect(useThemeStore.getState().theme).toBe("light");
    await userEvent.click(btn);
    expect(useThemeStore.getState().theme).toBe("system");
  });
});
