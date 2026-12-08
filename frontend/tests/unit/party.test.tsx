import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PartyMatch, PartyState } from "@/api/party";
import { REDUCED_MOTION } from "@/hooks/useMedia";
import Party from "@/pages/Party";
import PartyMatchPage from "@/pages/PartyMatch";
import PartyNew from "@/pages/PartyNew";
import { usePartyStore } from "@/store/party";
import { freshSession, useSession } from "@/store/session";
import { at, card, renderAt } from "./fixtures";
import { media } from "./setup";

function state(over: Partial<PartyState> = {}): PartyState {
  return {
    code: "ABCD",
    moods: ["cozy"],
    feeling: null,
    status: "open",
    host_member_id: "m1",
    you: "m1",
    members: [
      { id: "m1", name: "Nikhil", swipes: 2, likes: 1, is_host: true, is_you: true },
      { id: "m2", name: "Nisha", swipes: 5, likes: 3, is_host: false, is_you: false },
    ],
    match: null,
    runners_up: [],
    ...over,
  };
}

function pick(id = 7): PartyMatch {
  return {
    movie: card(id),
    group_percent: 88,
    everyone_liked: true,
    members: [
      { id: "m1", name: "Nikhil", percent: 91, action: "like" },
      { id: "m2", name: "Nisha", percent: 84, action: "pass" },
    ],
  };
}

type Handler = (url: string, init: RequestInit) => [number, unknown];

function mockFetch(handler: Handler) {
  const fn = vi.fn(async (url: string, init: RequestInit) => {
    const [status, body] = handler(url, init);
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

const routes = [
  at("/party/new", <PartyNew />),
  at("/party/:code", <Party />),
  at("/party/:code/match", <PartyMatchPage />),
  at("/mood", <p>mood</p>),
];

beforeEach(() => {
  media.add(REDUCED_MOTION);
  useSession.setState({ ...freshSession(), moods: ["cozy"] });
  usePartyStore.setState({ parties: {} });
});
afterEach(() => vi.unstubAllGlobals());

describe("Watch party", () => {
  it("creates a party, stores the token and goes to the party", async () => {
    const fetchMock = mockFetch((url) =>
      url === "/api/party"
        ? [201, { code: "ABCD", token: "t1", member_id: "m1", party: state() }]
        : url.endsWith("/cards")
          ? [200, { cards: [] }]
          : [200, state()],
    );
    renderAt(null, "/party/new", routes);
    fireEvent.change(screen.getByLabelText("Your name"), { target: { value: "Nikhil" } });
    fireEvent.click(screen.getByRole("button", { name: "Start party" }));
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/party/ABCD"));
    expect(usePartyStore.getState().parties.ABCD).toMatchObject({ token: "t1", member_id: "m1" });
    const body = JSON.parse(String((fetchMock.mock.calls[0] as [string, RequestInit])[1].body));
    expect(body).toMatchObject({ moods: ["cozy"], name: "Nikhil" });
    expect(JSON.parse(localStorage.getItem("vibespace-party") ?? "{}").state.parties.ABCD.token).toBe("t1");
  });

  it("says when a party code does not exist", async () => {
    mockFetch(() => [404, { error: { code: "not_found", message: "Not found" }, request_id: "r" }]);
    renderAt(null, "/party/ZZZZ", routes);
    expect(screen.getByRole("heading", { name: "Join ZZZZ" })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Your name"), { target: { value: "Anuj" } });
    fireEvent.click(screen.getByRole("button", { name: "Join party" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("No party with that code");
    expect(usePartyStore.getState().parties.ZZZZ).toBeUndefined();
  });

  it("shows the members and who else liked a card, sending the party token", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    const fetchMock = mockFetch((url) =>
      url.endsWith("/cards")
        ? [
            200,
            {
              cards: [
                { ...card(1), liked_by: ["Nisha", "Anuj"] },
                { ...card(2), liked_by: [] },
              ],
            },
          ]
        : [200, state()],
    );
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByText("Nisha")).toBeInTheDocument();
    expect(screen.getByText("Nikhil")).toBeInTheDocument();
    expect(screen.getByText("you")).toBeInTheDocument();
    expect(screen.getByText("Host")).toBeInTheDocument();
    expect(await screen.findByTestId("liked-by")).toHaveTextContent("Nisha and Anuj liked this");
    expect(screen.getByRole("button", { name: "Reveal group pick" })).toBeEnabled();
    const headers = (fetchMock.mock.calls[0] as [string, RequestInit])[1].headers as Record<string, string>;
    expect(headers["X-Party-Token"]).toBe("t1");
  });

  it("moves to the match screen when the party is matched", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch((url) =>
      url.endsWith("/cards") ? [200, { cards: [] }] : [200, state({ status: "matched", match: pick() })],
    );
    renderAt(null, "/party/ABCD", routes);
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/party/ABCD/match"));
    expect(usePartyStore.getState().parties.ABCD?.shownMatch).toBe(7);
  });

  it("shows the group match with each member's percent", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch(() => [
      200,
      state({ status: "matched", match: pick(), runners_up: [{ ...pick(8), group_percent: 70 }] }),
    ]);
    renderAt(null, "/party/ABCD/match", routes);
    expect(await screen.findByText("Movie 7")).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("It's a group match!");
    expect(screen.getByText("88%")).toBeInTheDocument();
    expect(screen.getByText("Everyone liked this")).toBeInTheDocument();
    const rows = screen.getAllByTestId("party-member-row");
    expect(rows[0]).toHaveTextContent("Nikhil");
    expect(rows[0]).toHaveTextContent("91%");
    expect(rows[1]).toHaveTextContent("84%");
    expect(screen.getByLabelText("passed")).toBeInTheDocument();
    expect(screen.getByText("Movie 8")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Leave party" }));
    expect(await screen.findByText("mood")).toBeInTheDocument();
    expect(usePartyStore.getState().parties.ABCD).toBeUndefined();
  });
});
