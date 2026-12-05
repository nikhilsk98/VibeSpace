import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "@/App";
import { AppProviders } from "@/providers";
import { useAuthStore } from "@/store/auth";
import { fakeApi, fakeAuth } from "./fixtures";

describe("App", () => {
  it("renders the browser router and the sign-in screen for signed-out users", async () => {
    useAuthStore.setState({ status: "loading", user: null });
    window.history.pushState({}, "", "/mood");
    render(
      <AppProviders auth={fakeAuth(null)} apiBaseUrl="http://api.test" api={fakeApi()}>
        <App />
      </AppProviders>,
    );
    expect(await screen.findByRole("button", { name: "Continue with Google" })).toBeInTheDocument();
  });

  it("builds its own API client and query client when none are given", async () => {
    useAuthStore.setState({ status: "loading", user: null });
    window.history.pushState({}, "", "/sign-in");
    render(
      <AppProviders auth={fakeAuth(null)} apiBaseUrl="http://api.test">
        <App />
      </AppProviders>,
    );
    expect(await screen.findByRole("heading", { name: "VibeSpace" })).toBeInTheDocument();
  });
});
