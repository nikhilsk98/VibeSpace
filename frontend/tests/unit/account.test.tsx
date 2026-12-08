import { act, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import { syncAfterSignIn } from "@/hooks/useAppEffects";
import { accountChanged, clearUserState, EMAIL_KEY } from "@/lib/account";
import { pendingSwipes, queueSwipe, resetSwipeSync } from "@/lib/swipeSync";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { useDeck } from "@/store/deck";
import { freshSession, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { card, fakeApi, fakeAuth } from "./fixtures";

const A = { uid: "alice", displayName: "Alice", email: "a@example.com", photoURL: null };
const B = { uid: "bob", displayName: "Bob", email: "b@example.com", photoURL: null };

/** Alice's night on this device: swipes, a seen answer, a match, earlier evenings, a deck, a cached answer. */
function aliceNight(client?: QueryClient): void {
  useSession.setState({ ...freshSession(), moods: ["cozy"], owner: "alice", earlier: [40, 41] });
  const s = useSession.getState();
  s.swipe(card(1), "like", 0);
  s.swipe(card(2), "superlike", 1);
  s.swipe(card(3), "seen", 2);
  s.setMatch({ result: { movie: card(2), match_percent: 90 }, moods: ["cozy"], at: 1 } as never);
  useDeck.setState({ key: "k", cards: [card(9)], generation: 4 });
  useSettings.setState({ theme: "light", services: [8], autoplay: false, sound: true, tutorialSeen: true });
  window.localStorage.setItem(EMAIL_KEY, "a@example.com");
  client?.setQueryData(["saved", "alice"], { items: [{ movie: card(2) }] });
  client?.setQueryData(["history", "alice"], { items: [{ movie: card(2) }] });
}

function expectWiped(client?: QueryClient): void {
  expect(useSession.getState()).toMatchObject({
    swipes: [],
    seen: [],
    match: null,
    earlier: [],
    owner: null,
  });
  expect(useDeck.getState()).toMatchObject({ key: "", cards: [], meter: null });
  expect(useSettings.getState()).toMatchObject({ theme: "dark", services: [], autoplay: true, sound: false });
  expect(useSettings.getState().tutorialSeen).toBe(true);
  expect(window.localStorage.getItem(EMAIL_KEY)).toBeNull();
  expect(pendingSwipes()).toEqual([]);
  if (client) expect(client.getQueryCache().getAll()).toEqual([]);
}

beforeEach(() => {
  resetSwipeSync();
  window.localStorage.clear();
  useSession.setState({ ...freshSession() });
  useAuth.setState({ user: null, available: false, ready: false });
});

describe("accountChanged", () => {
  it("wipes everything when the account signs out", () => {
    const client = new QueryClient();
    aliceNight(client);
    queueSwipe({ movie_id: 5, action: "like" }, ["cozy"], null);
    const generation = useDeck.getState().generation;
    expect(accountChanged("alice", null, client)).toBe(true);
    expectWiped(client);
    expect(useDeck.getState().generation).toBe(generation + 1); // an answer in flight for Alice is dropped
  });

  it("wipes everything on a switch straight to another account", () => {
    const client = new QueryClient();
    aliceNight(client);
    expect(accountChanged("alice", "bob", client)).toBe(true);
    expectWiped(client);
  });

  it("wipes a stored night of another account on page load (signed out elsewhere, or someone else signed in)", () => {
    aliceNight();
    expect(accountChanged(undefined, null)).toBe(true);
    expectWiped();
    aliceNight();
    expect(accountChanged(undefined, "bob")).toBe(true);
    expectWiped();
  });

  it("keeps the owner's night and a guest night", () => {
    aliceNight();
    expect(accountChanged(undefined, "alice")).toBe(false);
    expect(useSession.getState().swipes).toHaveLength(3);
    useSession.setState({ ...freshSession() });
    useSession.getState().swipe(card(7), "like", 0);
    expect(accountChanged(null, "bob")).toBe(false); // guest -> sign-in: the guest night goes to Bob
    expect(useSession.getState().swipes).toHaveLength(1);
  });

  it("clearUserState also works without a query client", () => {
    aliceNight();
    clearUserState();
    expectWiped();
  });
});

describe("syncAfterSignIn", () => {
  it("never sends another account's night to the account signing in", async () => {
    const api = fakeApi();
    vi.mocked(api.me).mockResolvedValue({ services: [], theme: "dark" } as never);
    setServices({ api });
    aliceNight();
    await syncAfterSignIn("bob");
    expect(api.swipes).not.toHaveBeenCalled();
    expect(useSession.getState()).toMatchObject({ swipes: [], match: null, owner: "bob" });
  });

  it("sends a guest night once to the account that signed in, which then owns it", async () => {
    const api = fakeApi();
    vi.mocked(api.me).mockResolvedValue({ services: [], theme: "dark" } as never);
    setServices({ api });
    useSession.getState().swipe(card(7), "like", 0);
    await syncAfterSignIn("bob");
    await syncAfterSignIn("bob");
    expect(api.swipes).toHaveBeenCalledTimes(1);
    expect(vi.mocked(api.swipes).mock.calls[0]?.[0]).toMatchObject({
      guest_sync: true,
      swipes: [{ movie_id: 7 }],
    });
    expect(useSession.getState().owner).toBe("bob");
  });
});

describe("the session store migration", () => {
  it("gives a v1 night to the account it was synced to, so another account never receives it", async () => {
    window.localStorage.setItem(
      "vibespace-session",
      JSON.stringify({ state: { ...freshSession(), syncedUid: "alice", swipes: [] }, version: 1 }),
    );
    await useSession.persist.rehydrate();
    expect(useSession.getState().owner).toBe("alice");
    expect("syncedUid" in useSession.getState()).toBe(false);
  });
});

describe("the app", () => {
  it("shows none of Alice's night after Alice signs out and Bob signs in", async () => {
    const api = fakeApi();
    vi.mocked(api.config).mockResolvedValue({ firebase: null } as never);
    vi.mocked(api.me).mockResolvedValue({ services: [], theme: "dark" } as never);
    const auth = fakeAuth(A);
    setServices({ api, auth });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    aliceNight(client);
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={["/matches"]}>
          <App />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await waitFor(() => expect(useAuth.getState().user?.uid).toBe("alice"));
    expect(useSession.getState().swipes).toHaveLength(3); // Alice's own night stays while she is signed in
    await act(async () => auth.signOut());
    await waitFor(() => expect(useSession.getState().swipes).toEqual([]));
    expectWiped(client);
    await act(async () => (auth as unknown as { emit(u: typeof B): void }).emit(B));
    await waitFor(() => expect(useSession.getState().owner).toBe("bob"));
    expect(api.swipes).not.toHaveBeenCalled();
    expect(screen.queryByText(card(2).title)).toBeNull();
  });
});
