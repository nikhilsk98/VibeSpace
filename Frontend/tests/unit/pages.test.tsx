import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "@/api/client";
import { useDeckStore } from "@/store/deck";
import { card, fakeApi, fakeAuth, renderApp } from "./fixtures";

describe("routing and auth", () => {
  it("sends signed-out users to sign-in and signs in with Google", async () => {
    const auth = fakeAuth(null);
    const { router } = renderApp("/profile", { auth });
    await userEvent.click(await screen.findByRole("button", { name: "Continue with Google" }));
    expect(auth.signInWithGoogle).toHaveBeenCalled();
    await waitFor(() => expect(router.state.location.pathname).toBe("/profile"));
  });

  it("shows sign-in errors", async () => {
    const auth = fakeAuth(null);
    auth.signInWithGoogle = vi.fn(async () => Promise.reject(new Error("popup closed")));
    renderApp("/sign-in", { auth });
    await userEvent.click(await screen.findByRole("button", { name: "Continue with Google" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("popup closed");
  });

  it("redirects / to the mood picker and shows a not-found page", async () => {
    const { router } = renderApp("/");
    await screen.findByRole("heading", { name: "Pick a mood" });
    expect(router.state.location.pathname).toBe("/mood");
    await router.navigate("/nope");
    expect(await screen.findByRole("heading", { name: "Page not found" })).toBeInTheDocument();
  });

  it("shows a loading state while sign-in is checked", () => {
    const auth = fakeAuth();
    auth.onChange = () => () => undefined;
    renderApp("/mood", { auth });
    expect(screen.getByRole("status")).toHaveTextContent("Checking your sign-in");
  });
});

describe("mood picker and deck", () => {
  it("starts a session with the chosen mood, current mood and filters", async () => {
    const { api, router } = renderApp("/mood");
    await userEvent.click(await screen.findByLabelText(/Cozy/));
    await userEvent.selectOptions(screen.getByLabelText(/How do you feel/), "tired");
    await userEvent.type(screen.getByLabelText(/Max runtime/), "120");
    await userEvent.click(screen.getByLabelText("Hindi"));
    await userEvent.click(screen.getByLabelText("Hindi"));
    await userEvent.click(screen.getByLabelText("French"));
    await userEvent.click(screen.getByRole("button", { name: "Start swiping" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/deck/s1"));
    expect(api.createSession).toHaveBeenCalledWith({
      mood: "cozy",
      current_mood: "tired",
      filters: { languages: ["fr"], max_runtime: 120, exclude_genres: [] },
      k: 10,
    });
    expect(await screen.findByRole("heading", { name: /Movie 1/ })).toBeInTheDocument();
  });

  it("shows mood loading errors and session errors", async () => {
    const api = fakeApi({ moods: vi.fn(async () => Promise.reject(new ApiError(503, "down", "r"))) });
    renderApp("/mood", { api });
    expect(await screen.findByText("down")).toBeInTheDocument();
    const api2 = fakeApi({
      createSession: vi.fn(async () => Promise.reject(new ApiError(422, "bad mood", "r"))),
    });
    renderApp("/mood", { api: api2 });
    await userEvent.click(await screen.findByRole("button", { name: "Start swiping" }));
    expect(await screen.findByText("bad mood")).toBeInTheDocument();
  });

  it("loads a deck on reload, swipes optimistically and takes the server's next cards", async () => {
    const { api } = renderApp("/deck/s1");
    expect(await screen.findByRole("heading", { name: /Movie 1/ })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Like/ }));
    expect(api.swipe).toHaveBeenCalledWith("s1", 1, "like");
    await waitFor(() => expect(screen.getByLabelText("Swipe deck")).toHaveAttribute("data-queue", "2,7,8"));
    expect(screen.getByRole("heading", { name: /Movie 2/ })).toBeInTheDocument();
    expect(screen.getByText(/1 swiped · 1 liked/)).toBeInTheDocument();
  });

  it("puts the card back when a swipe fails", async () => {
    const api = fakeApi({ swipe: vi.fn(async () => Promise.reject(new ApiError(500, "swipe failed", "r"))) });
    renderApp("/deck/s1", { api });
    await screen.findByRole("heading", { name: /Movie 1/ });
    await userEvent.click(screen.getByRole("button", { name: /Skip/ }));
    expect(await screen.findByText("swipe failed")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Movie 1/ })).toBeInTheDocument();
  });

  it("shows deck load errors", async () => {
    const api = fakeApi({
      sessionCards: vi.fn(async () => Promise.reject(new ApiError(404, "session not found", "r"))),
    });
    renderApp("/deck/zzz", { api });
    expect(await screen.findByText("session not found")).toBeInTheDocument();
    expect(useDeckStore.getState().decks.zzz).toBeUndefined();
  });
});

describe("profile", () => {
  it("shows the taste radar and liked movies", async () => {
    renderApp("/profile");
    expect(await screen.findByRole("img", { name: /radar/ })).toBeInTheDocument();
    expect(await screen.findByTestId("likes-list")).toHaveTextContent("Movie 1");
  });
  it("shows empty and error states", async () => {
    const api = fakeApi({
      me: vi.fn(async () => ({
        uid: "u1",
        display_name: null,
        email: null,
        n_likes: 0,
        n_sessions: 0,
        profile_dna: null,
      })),
      likes: vi.fn(async () => ({ likes: [] })),
    });
    renderApp("/profile", { api });
    expect(await screen.findByText("No taste profile yet")).toBeInTheDocument();
    expect(await screen.findByText("Nothing liked yet")).toBeInTheDocument();
    const api2 = fakeApi({
      me: vi.fn(async () => Promise.reject(new ApiError(500, "me failed", "r"))),
      likes: vi.fn(async () => Promise.reject(new ApiError(500, "likes failed", "r"))),
    });
    renderApp("/profile", { api: api2 });
    expect(await screen.findByText("me failed")).toBeInTheDocument();
    expect(await screen.findByText("likes failed")).toBeInTheDocument();
  });
});

describe("rooms", () => {
  it("joins by code and creates rooms", async () => {
    const { api, router } = renderApp("/rooms");
    await userEvent.type(await screen.findByLabelText("Room code"), " abc123 ");
    await userEvent.click(screen.getByRole("button", { name: "Join" }));
    expect(api.joinRoom).toHaveBeenCalledWith("ABC123");
    await waitFor(() => expect(router.state.location.pathname).toBe("/rooms/r1"));
    await router.navigate("/rooms");
    await userEvent.click(await screen.findByRole("button", { name: "Create room" }));
    await waitFor(() => expect(api.createRoom).toHaveBeenCalled());
  });

  it("shows join and create errors", async () => {
    const api = fakeApi({
      joinRoom: vi.fn(async () => Promise.reject(new ApiError(404, "no room with that code", "r"))),
      createRoom: vi.fn(async () => Promise.reject(new ApiError(422, "bad room", "r"))),
      moods: vi.fn(async () => Promise.reject(new ApiError(503, "moods down", "r"))),
    });
    renderApp("/rooms", { api });
    await userEvent.type(screen.getByLabelText("Room code"), "ZZZZ");
    await userEvent.click(screen.getByRole("button", { name: "Join" }));
    expect(await screen.findByText("no room with that code")).toBeInTheDocument();
    expect(await screen.findByText("moods down")).toBeInTheDocument();
  });

  it("shows the room, swipes, and live results with each member's match and fairness", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    const { api } = renderApp("/rooms/r1");
    expect(await screen.findByTestId("room-code")).toHaveTextContent("ABC123");
    expect(screen.getByTestId("room-members")).toHaveTextContent("2 members: You, Bob");
    const results = await screen.findByTestId("room-results");
    expect(within(results).getByText(/fairness 75%/)).toBeInTheDocument();
    expect(within(results).getByText("60%")).toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: /Like/ }));
    expect(api.roomSwipe).toHaveBeenCalledWith("r1", 11, "like");
    await waitFor(() => expect(screen.getByLabelText("Swipe deck")).toHaveAttribute("data-queue", "12,13"));
    await userEvent.click(screen.getByRole("button", { name: "Copy link" }));
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining("/join/ABC123"));
    expect(await screen.findByRole("button", { name: "Link copied" })).toBeInTheDocument();
  });

  it("handles a failed room swipe, empty results and clipboard errors", async () => {
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: vi.fn(async () => Promise.reject(new Error("no"))) },
      configurable: true,
    });
    const api = fakeApi({
      room: vi.fn(async () => ({
        room_id: "r1",
        code: "ABC123",
        mood: "cozy",
        host_uid: "u1",
        status: "open" as const,
        members: [{ uid: "u1", display_name: null, n_swipes: 0 }],
      })),
      roomResults: vi.fn(async () => ({ room_id: "r1", n_members: 1, results: [] })),
      roomSwipe: vi.fn(async () => Promise.reject(new ApiError(500, "room swipe failed", "r"))),
    });
    renderApp("/rooms/r1", { api });
    expect(await screen.findByText("No results yet")).toBeInTheDocument();
    expect(screen.getByTestId("room-members")).toHaveTextContent("1 member: You");
    await userEvent.click(await screen.findByRole("button", { name: /Skip/ }));
    expect(await screen.findByText("room swipe failed")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Copy link" }));
    expect(screen.getByRole("button", { name: "Copy link" })).toBeInTheDocument();
  });

  it("shows room errors", async () => {
    const api = fakeApi({
      room: vi.fn(async () => Promise.reject(new ApiError(404, "room not found", "r"))),
    });
    renderApp("/rooms/x", { api });
    expect(await screen.findByText("room not found")).toBeInTheDocument();
    const api2 = fakeApi({
      roomCards: vi.fn(async () => Promise.reject(new ApiError(500, "cards failed", "r"))),
      roomResults: vi.fn(async () => Promise.reject(new ApiError(500, "results failed", "r"))),
    });
    renderApp("/rooms/r1", { api: api2 });
    expect(await screen.findByText("cards failed")).toBeInTheDocument();
    expect(await screen.findByText("results failed")).toBeInTheDocument();
  });

  it("joins through a deep link", async () => {
    const { api, router } = renderApp("/join/abc123");
    await waitFor(() => expect(router.state.location.pathname).toBe("/rooms/r1"));
    expect(api.joinRoom).toHaveBeenCalledTimes(1);
    expect(api.joinRoom).toHaveBeenCalledWith("ABC123");
    const api2 = fakeApi({
      joinRoom: vi.fn(async () => Promise.reject(new ApiError(404, "expired link", "r"))),
    });
    renderApp("/join/old", { api: api2 });
    expect(await screen.findByText("expired link")).toBeInTheDocument();
  });
});

describe("settings", () => {
  it("changes theme, signs out, and deletes data after confirmation", async () => {
    const auth = fakeAuth();
    const { api } = renderApp("/settings", { auth });
    expect(await screen.findByText(/Signed in as ada@example.com/)).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Theme"), "dark");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    await userEvent.click(screen.getByRole("button", { name: "Delete my data" }));
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete my data" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes, delete" }));
    await waitFor(() => expect(auth.signOut).toHaveBeenCalled());
    expect(api.deleteMe).toHaveBeenCalled();
    expect(await screen.findByRole("button", { name: "Continue with Google" })).toBeInTheDocument();
  });

  it("signs out and shows delete errors", async () => {
    const auth = fakeAuth();
    const api = fakeApi({
      deleteMe: vi.fn(async () => Promise.reject(new ApiError(500, "delete failed", "r"))),
    });
    renderApp("/settings", { auth, api });
    await userEvent.click(await screen.findByRole("button", { name: "Delete my data" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes, delete" }));
    expect(await screen.findByText("delete failed")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(auth.signOut).toHaveBeenCalled();
  });
});

describe("cards fixture", () => {
  it("has three reasons", () => expect(card(1).why).toHaveLength(3));
});
