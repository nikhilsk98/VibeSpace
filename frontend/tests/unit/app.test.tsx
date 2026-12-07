import { act, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import { syncAfterSignIn } from "@/hooks/useAppEffects";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { freshSession, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";
import { card, fakeApi, fakeAuth } from "./fixtures";

beforeEach(() => {
  useSession.setState({ ...freshSession(), moods: ["hyped"], feeling: "bored" });
  useSettings.setState({ theme: "dark", services: [8], autoplay: true, sound: false });
  useAuth.setState({ user: null, available: false, ready: false });
});

function renderApp(path = "/") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("App", () => {
  it("renders the landing page, applies the theme and starts sign-in", async () => {
    const api = fakeApi();
    const auth = fakeAuth();
    vi.mocked(api.config).mockResolvedValue({ firebase: null } as never);
    setServices({ api, auth });
    useSettings.setState({ theme: "light" });
    renderApp();
    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Swipe. Match. Watch.");
    expect(document.documentElement.dataset.theme).toBe("light");
    await waitFor(() => expect(useAuth.getState().ready).toBe(true));
  });

  it("shows toasts", async () => {
    setServices({ api: fakeApi(), auth: fakeAuth() });
    renderApp("/nowhere");
    act(() => useUi.getState().showToast("Saved"));
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });
});

describe("syncAfterSignIn", () => {
  it("sends tonight's guest swipes once, then seeds the account services", async () => {
    const api = fakeApi();
    vi.mocked(api.me).mockResolvedValue({
      display_name: "Alex",
      email: null,
      photo_url: null,
      services: [],
      theme: "light",
      trailer_autoplay: false,
      trailer_sound: true,
    } as never);
    setServices({ api });
    const s = useSession.getState();
    s.swipe(card(1), "like", 0);
    s.swipe(card(2), "seen", 1);
    s.setMatch({ result: { movie: card(1), match_percent: 91 }, moods: ["hyped"], at: 1 } as never);
    await syncAfterSignIn("u1");
    expect(api.swipes).toHaveBeenCalledWith({
      swipes: [{ movie_id: 1, action: "like" }],
      moods: ["hyped"],
      feeling: "bored",
      seen: [{ id: 2, rating: null }],
      // the live % the match was revealed with (the match screen's number), not the lower % its card was dealt with
      match: { movie_id: 1, moods: ["hyped"], match_percent: 91, feeling: "bored" },
      guest_sync: true,
    });
    expect(api.updateMe).toHaveBeenCalledWith({ services: [8] });
    expect(useSettings.getState()).toMatchObject({ theme: "light", autoplay: false, sound: true });
    await syncAfterSignIn("u1");
    expect(api.swipes).toHaveBeenCalledTimes(1);
  });

  it("takes the account's services when it has some, and sends nothing for an empty session", async () => {
    const api = fakeApi();
    vi.mocked(api.me).mockResolvedValue({
      services: [15],
      theme: "dark",
      trailer_autoplay: true,
      trailer_sound: false,
    } as never);
    setServices({ api });
    useSession.setState({ moods: [], feeling: null });
    await syncAfterSignIn("u2");
    expect(api.swipes).not.toHaveBeenCalled();
    expect(useSettings.getState().services).toEqual([15]);
  });

  it("runs when a user signs in", async () => {
    const api = fakeApi();
    const auth = fakeAuth();
    setServices({ api, auth });
    vi.mocked(api.config).mockResolvedValue({ firebase: null } as never);
    renderApp();
    await screen.findByRole("heading", { level: 1 });
    act(() => auth.emit({ uid: "u3", displayName: "Sam", email: "s@x.y", photoURL: null }));
    await waitFor(() => expect(api.me).toHaveBeenCalled());
  });
});
