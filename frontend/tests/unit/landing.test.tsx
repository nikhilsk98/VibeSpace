import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SignInSheet } from "@/components/SignInSheet";
import Landing from "@/pages/Landing";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { useUi } from "@/store/ui";
import { LAPTOP } from "@/hooks/useMedia";
import { fakeAuth, renderAt } from "./fixtures";
import { media } from "./setup";

describe("Landing", () => {
  it("shows the headline, the guest-mode note, Find my movie and the poster wall", async () => {
    const { api } = renderAt(<Landing />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Pick a mood.We'll pick the movie.");
    expect(screen.getByRole("link", { name: "Find my movie" })).toHaveAttribute("href", "/mood");
    expect(screen.getByText(/Starts in/)).toHaveTextContent(
      "Starts in guest mode. Sign in anytime to save your matches.",
    );
    await waitFor(() =>
      expect(screen.getByTestId("poster-wall").querySelectorAll("img").length).toBeGreaterThan(0),
    );
    expect(api.posters).toHaveBeenCalled();
  });
});

describe("SignInSheet", () => {
  function open(available = true) {
    const auth = fakeAuth();
    setServices({ auth });
    useAuth.setState({ available, user: null });
    renderAt(<SignInSheet />);
    act(() => useUi.getState().openSignIn());
    return auth;
  }

  it("has the title, three perks, Google, the email link and Not now", () => {
    open();
    expect(screen.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeInTheDocument();
    expect(screen.getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      "Keep your matches and watchlist",
      "Remember your streaming services",
      "Better picks the more you swipe",
    ]);
    expect(screen.getByRole("button", { name: /Continue with Google/ })).toHaveFocus();
    expect(
      screen.getByText("No password needed. We only use your email to sign you in."),
    ).toBeInTheDocument();
  });

  it("signs in with Google and closes", async () => {
    const auth = open();
    fireEvent.click(screen.getByRole("button", { name: /Continue with Google/ }));
    await waitFor(() => expect(useUi.getState().signInOpen).toBe(false));
    expect(auth.signInWithGoogle).toHaveBeenCalled();
  });

  it("shows a friendly error when Google fails", async () => {
    const auth = open();
    (auth.signInWithGoogle as unknown as { mockRejectedValueOnce(e: unknown): void }).mockRejectedValueOnce({
      code: "auth/popup-closed-by-user",
    });
    fireEvent.click(screen.getByRole("button", { name: /Continue with Google/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Sign-in was closed before it finished.");
  });

  it("checks the email, sends the link and remembers the address", async () => {
    const auth = open();
    fireEvent.click(screen.getByRole("button", { name: "Email me a sign-in link" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Enter your email address.");
    fireEvent.change(screen.getByLabelText("Email"), { target: { value: "sam@example.com" } });
    fireEvent.click(screen.getByRole("button", { name: "Email me a sign-in link" }));
    expect(await screen.findByText(/Link sent. Check your inbox/)).toBeInTheDocument();
    expect(auth.sendEmailLink).toHaveBeenCalledWith(
      "sam@example.com",
      `${window.location.origin}/auth/finish`,
    );
    expect(localStorage.getItem("vibespace-email-for-signin")).toBe("sam@example.com");
  });

  it("Not now, Escape and a tap outside close it", () => {
    open();
    fireEvent.click(screen.getByRole("button", { name: "Not now, keep guest mode" }));
    expect(useUi.getState().signInOpen).toBe(false);
    act(() => useUi.getState().openSignIn());
    fireEvent.keyDown(document, { key: "Escape" });
    expect(useUi.getState().signInOpen).toBe(false);
    act(() => useUi.getState().openSignIn());
    fireEvent.click(screen.getByTestId("scrim"));
    expect(useUi.getState().signInOpen).toBe(false);
  });

  it("explains when sign-in is not available", () => {
    open(false);
    expect(screen.getByRole("button", { name: /Continue with Google/ })).toBeDisabled();
    expect(screen.getByText(/Sign-in isn't available right now/)).toBeInTheDocument();
  });
});

describe("Landing on a laptop", () => {
  it("shows the top navigation without tabs", async () => {
    media.add(LAPTOP);
    renderAt(<Landing />);
    expect(screen.getByRole("link", { name: "Find my movie" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("poster-wall").children.length).toBe(5));
  });
});
