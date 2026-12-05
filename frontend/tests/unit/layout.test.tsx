import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Frame, Who } from "@/components/Layout";
import { useAuth } from "@/store/auth";
import { useUi } from "@/store/ui";
import { renderAt } from "./fixtures";

describe("Frame", () => {
  it("shows the three tabs and marks the current one", () => {
    renderAt(
      <Frame>
        <p>content</p>
      </Frame>,
      "/matches",
    );
    const tabs = screen.getAllByRole("navigation", { name: "Main" });
    expect(tabs.length).toBe(2); // laptop header + phone tabs
    for (const label of ["Swipe", "Matches", "Profile"])
      expect(screen.getAllByRole("link", { name: label }).length).toBe(2);
    expect(screen.getAllByRole("link", { name: "Matches" })[0]).toHaveAttribute("aria-current", "page");
  });

  it("guests get Sign in (opens the sheet) or the Guest mode pill; users their avatar", async () => {
    useAuth.setState({ user: null });
    const { unmount } = renderAt(<Who />);
    screen.getByRole("button", { name: "Sign in" }).click();
    expect(useUi.getState().signInOpen).toBe(true);
    unmount();
    const pill = renderAt(<Who guest="pill" />);
    expect(screen.getByText("Guest mode")).toBeInTheDocument();
    pill.unmount();
    useAuth.setState({ user: { uid: "u", displayName: "Alex", email: null, photoURL: null } });
    renderAt(<Who />);
    expect(screen.getByRole("link", { name: "Profile" })).toHaveTextContent("A");
  });
});
