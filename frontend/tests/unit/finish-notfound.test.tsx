import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { EMAIL_KEY } from "@/components/SignInSheet";
import AuthFinish from "@/pages/AuthFinish";
import NotFound from "@/pages/NotFound";
import { setServices } from "@/services";
import { useAuth } from "@/store/auth";
import { useSession } from "@/store/session";
import { useUi } from "@/store/ui";
import { at, fakeAuth, renderAt } from "./fixtures";

const routes = (
  <>
    {at("/auth/finish", <AuthFinish />)}
    {at("/swipe", <p>swipe page</p>)}
    {at("/mood", <p>mood page</p>)}
    {at("/", <p>start page</p>)}
  </>
);

describe("AuthFinish", () => {
  beforeEach(() => {
    window.localStorage.clear();
    useAuth.setState({ ready: true, user: null, available: true });
    useSession.setState({ moods: [] });
    useUi.setState({ signInOpen: false });
  });

  it("finishes with the saved email and returns to the flow", async () => {
    const auth = fakeAuth();
    setServices({ auth });
    window.localStorage.setItem(EMAIL_KEY, "sam@example.com");
    useSession.setState({ moods: ["cozy"] });
    window.history.pushState({}, "", "/auth/finish?oobCode=x");
    renderAt(<AuthFinish />, "/auth/finish?oobCode=x", routes);
    expect(await screen.findByText("swipe page")).toBeInTheDocument();
    expect(auth.completeEmailLink).toHaveBeenCalledWith(
      "sam@example.com",
      expect.stringContaining("/auth/finish?oobCode=x"),
    );
    window.history.pushState({}, "", "/");
    expect(window.localStorage.getItem(EMAIL_KEY)).toBeNull();
    expect(useUi.getState().toast).toBe("Signed in");
  });

  it("goes to the mood check when no mood is picked yet", async () => {
    setServices({ auth: fakeAuth() });
    window.localStorage.setItem(EMAIL_KEY, "sam@example.com");
    renderAt(<AuthFinish />, "/auth/finish", routes);
    expect(await screen.findByText("mood page")).toBeInTheDocument();
  });

  it("waits until the auth state is known", async () => {
    const auth = fakeAuth();
    setServices({ auth });
    useAuth.setState({ ready: false });
    renderAt(<AuthFinish />, "/auth/finish", routes);
    expect(screen.getByRole("status")).toHaveTextContent("Signing you in");
    expect(auth.isEmailLink).not.toHaveBeenCalled();
  });

  it("asks for the email on another device and checks it", async () => {
    const auth = fakeAuth();
    setServices({ auth });
    renderAt(<AuthFinish />, "/auth/finish", routes);
    const field = await screen.findByLabelText("Email");
    fireEvent.click(screen.getByRole("button", { name: "Finish signing in" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter the email address");
    fireEvent.change(field, { target: { value: "sam@example.com" } });
    fireEvent.click(screen.getByRole("button", { name: "Finish signing in" }));
    expect(await screen.findByText("mood page")).toBeInTheDocument();
    expect(auth.completeEmailLink).toHaveBeenCalledWith("sam@example.com", expect.any(String));
  });

  it("explains a link that is not a sign-in link", async () => {
    setServices({ auth: fakeAuth(null, { isEmailLink: async () => false }) });
    renderAt(<AuthFinish />, "/auth/finish", routes);
    expect(await screen.findByRole("heading", { name: "This link doesn't sign you in" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Keep guest mode" }));
    expect(await screen.findByText("start page")).toBeInTheDocument();
  });

  it("shows an expired link and offers a new one", async () => {
    window.localStorage.setItem(EMAIL_KEY, "sam@example.com");
    const expired = Object.assign(new Error("x"), { code: "auth/expired-action-code" });
    setServices({ auth: fakeAuth(null, { completeEmailLink: async () => Promise.reject(expired) }) });
    renderAt(<AuthFinish />, "/auth/finish", routes);
    expect(await screen.findByRole("alert")).toHaveTextContent("expired or was already used");
    fireEvent.click(screen.getByRole("button", { name: "Send a new link" }));
    await waitFor(() => expect(useUi.getState().signInOpen).toBe(true));
    expect(await screen.findByText("start page")).toBeInTheDocument();
  });

  it("keeps the email form when a typed email fails", async () => {
    const wrong = Object.assign(new Error("x"), { code: "auth/invalid-email" });
    setServices({ auth: fakeAuth(null, { completeEmailLink: async () => Promise.reject(wrong) }) });
    renderAt(<AuthFinish />, "/auth/finish", routes);
    fireEvent.change(await screen.findByLabelText("Email"), { target: { value: "x@y.co" } });
    fireEvent.click(screen.getByRole("button", { name: "Finish signing in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("doesn't look right");
    expect(screen.getByLabelText("Email")).toHaveValue("x@y.co");
  });
});

describe("NotFound", () => {
  it("points a new visitor to the mood check", () => {
    useSession.setState({ moods: [] });
    renderAt(<NotFound />, "/nope");
    expect(screen.getByRole("heading", { name: "This page isn't here" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Pick a mood" })).toHaveAttribute("href", "/mood");
    expect(screen.getByRole("link", { name: "Go to the start" })).toHaveAttribute("href", "/");
  });

  it("points back to the deck when a mood is picked", () => {
    useSession.setState({ moods: ["cozy"] });
    renderAt(<NotFound />, "/nope");
    expect(screen.getByRole("link", { name: "Back to swiping" })).toHaveAttribute("href", "/swipe");
  });
});
