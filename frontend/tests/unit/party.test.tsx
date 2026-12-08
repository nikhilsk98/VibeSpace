import { fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PartyMatch, PartyState } from "@/api/party";
import { REDUCED_MOTION } from "@/hooks/useMedia";
import Party from "@/pages/Party";
import PartyMatchPage from "@/pages/PartyMatch";
import PartyNew from "@/pages/PartyNew";
import { useAuth } from "@/store/auth";
import { usePartyStore } from "@/store/party";
import { freshSession, useSession } from "@/store/session";
import { useLocation } from "react-router-dom";
import { at, card, renderAt } from "./fixtures";

function DetailsProbe() {
  const state = useLocation().state as { fromParty?: string } | null;
  return <p data-testid="details-probe">details from {state?.fromParty ?? "nowhere"}</p>;
}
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
  at("/movie/:idSlug", <DetailsProbe />),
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
    expect(usePartyStore.getState().parties.ABCD?.shownMatch).toBe("7:pick");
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

  it("shows the bridge badge and the far-tastes banner (dismissible)", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch((url) =>
      url.endsWith("/cards")
        ? [200, { cards: [{ ...card(1), liked_by: [], bridge: true }] }]
        : [200, state({ taste_gap: "far" })],
    );
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByTestId("bridge")).toHaveTextContent("Something for everyone");
    expect(await screen.findByText(/Your tastes are pretty different tonight/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByText(/Your tastes are pretty different tonight/)).not.toBeInTheDocument();
    expect(document.querySelector(".deck.party-deck")).not.toBeNull();
  });

  it("asks the host to reveal a compromise or start a vote when there is no perfect match", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    const fetchMock = mockFetch((url) =>
      url.endsWith("/cards")
        ? [200, { cards: [] }]
        : url.endsWith("/vote/start")
          ? [
              200,
              {
                party: state({
                  status: "voting",
                  vote: { options: [pick(7)], votes_cast: 0, members_total: 2, your_vote: null },
                }),
              },
            ]
          : [200, state({ suggest_reveal: true })],
    );
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByRole("heading", { name: "No perfect match yet" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reveal best compromise" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Start a quick vote" }));
    await waitFor(() =>
      expect(fetchMock.mock.calls.some(([u]) => String(u).endsWith("/vote/start"))).toBe(true),
    );
  });

  it("lets everyone vote and shows how many voted", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m2");
    const vote = (your: number | null, cast: number) => ({
      options: [pick(7), { ...pick(8), group_percent: 75 }, { ...pick(9), group_percent: 60 }],
      votes_cast: cast,
      members_total: 2,
      your_vote: your,
    });
    const fetchMock = mockFetch((url) =>
      url.endsWith("/vote")
        ? [200, { party: state({ status: "voting", vote: vote(8, 1), you: "m2" }) }]
        : [200, state({ status: "voting", vote: vote(null, 0), you: "m2" })],
    );
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByText("0 of 2 voted")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Movie 8/ }));
    expect(await screen.findByText("1 of 2 voted")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Movie 8/ })).toHaveAttribute("aria-pressed", "true");
    const call = fetchMock.mock.calls.find(([u]) => String(u).endsWith("/vote")) as [string, RequestInit];
    expect(JSON.parse(String(call[1].body))).toEqual({ movie_id: 8 });
  });

  it("says the host ended the party and forgets the token", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m2");
    mockFetch(() => [409, { error: { code: "party_closed", message: "Closed" }, request_id: "r" }]);
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByText("The host ended this party")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Start your own" })).toHaveAttribute("href", "/mood");
    expect(usePartyStore.getState().parties.ABCD).toBeUndefined();
  });

  it("titles a compromise and offers the host a quick vote", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch(() => [
      200,
      state({ status: "matched", match: { ...pick(), perfect: false, everyone_liked: false } }),
    ]);
    renderAt(null, "/party/ABCD/match", routes);
    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "No perfect match tonight — here's the best compromise",
    );
    expect(await screen.findByRole("button", { name: "Start a quick vote" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Keep swiping" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "End party" })).toBeInTheDocument();
  });

  it("titles a pick that not everyone liked as tonight's group pick", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch(() => [200, state({ status: "matched", match: { ...pick(), everyone_liked: false } })]);
    renderAt(null, "/party/ABCD/match", routes);
    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Tonight's group pick");
  });

  it("follows the party from the match screen: a vote started by the host opens the vote", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    let calls = 0;
    mockFetch((url) => {
      if (url.endsWith("/cards")) return [200, { cards: [] }];
      calls += 1;
      return calls === 1
        ? [200, state({ status: "matched", match: pick() })]
        : [200, state({ status: "voting" })];
    });
    renderAt(null, "/party/ABCD/match", routes);
    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("It's a group match!");
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent(/^\/party\/ABCD$/), {
      timeout: 6000,
    });
  });

  it("a tap on a party card opens its details, marked as from the party", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch((url) =>
      url.endsWith("/cards") ? [200, { cards: [{ ...card(1), liked_by: [] }] }] : [200, state()],
    );
    renderAt(null, "/party/ABCD", routes);
    await screen.findByRole("heading", { level: 2, name: "Movie 1" });
    fireEvent.click(screen.getByRole("button", { name: "Tap for details: Movie 1" }));
    expect(await screen.findByTestId("details-probe")).toHaveTextContent("details from ABCD");
  });

  it("undo is off until a swipe, then puts the card back on top", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    const fetchMock = mockFetch((url) => {
      if (url.endsWith("/cards"))
        return [200, { cards: [card(1), card(2)].map((c) => ({ ...c, liked_by: [] })) }];
      if (url.endsWith("/undo")) return [200, { movie_id: 1, party: state() }];
      return [200, url.endsWith("/swipes") ? { party: state() } : state()];
    });
    renderAt(null, "/party/ABCD", routes);
    await screen.findByRole("heading", { level: 2, name: "Movie 1" });
    const undo = screen.getByRole("button", { name: "Undo" });
    expect(undo).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Like" }));
    await screen.findByRole("heading", { level: 2, name: "Movie 2" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Undo" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(await screen.findByRole("heading", { level: 2, name: "Movie 1" })).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/party/ABCD/undo"))).toBe(true);
  });

  it("the swipe buttons carry hover tips with their keys", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch((url) =>
      url.endsWith("/cards") ? [200, { cards: [{ ...card(1), liked_by: [] }] }] : [200, state()],
    );
    renderAt(null, "/party/ABCD", routes);
    await screen.findByRole("heading", { level: 2, name: "Movie 1" });
    const tips = ["Pass", "Super like", "Like", "Seen it"].map((n) =>
      screen.getByRole("button", { name: n }).getAttribute("data-tip"),
    );
    expect(tips).toEqual(["Pass (←)", "Super like (↑)", "Like (→)", "Seen it (↓)"]);
  });

  it("the host can start a quick vote from any group pick, not only a compromise", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    mockFetch(() => [200, state({ status: "matched", match: { ...pick(), perfect: true } })]);
    renderAt(null, "/party/ABCD/match", routes);
    expect(await screen.findByRole("button", { name: "Not sure? Start a quick vote" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Movie 7" })).toHaveAttribute(
      "href",
      expect.stringContaining("/movie/7"),
    );
  });

  it("prefills the name with the signed-in account's name", () => {
    useAuth.setState({ user: { uid: "u1", displayName: "Alex", email: null, photoURL: null } });
    mockFetch(() => [200, {}]);
    renderAt(null, "/party/new", routes);
    expect(screen.getByLabelText("Your name")).toHaveValue("Alex");
    useAuth.setState({ user: null });
  });

  it("a guest's Leave party tells the server, forgets the token and goes to the mood check", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m2");
    const guest = state({ you: "m2" });
    guest.members = guest.members.map((m) => ({ ...m, is_you: m.id === "m2" }));
    const fetchMock = mockFetch((url) => (url.endsWith("/cards") ? [200, { cards: [] }] : [200, guest]));
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByText("Nisha")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Leave party" }));
    expect(await screen.findByText("mood")).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([u, i]) => u === "/api/party/ABCD/leave" && i.method === "POST")).toBe(
      true,
    );
    expect(usePartyStore.getState().parties.ABCD).toBeUndefined();
  });

  it("the host can finish the vote once someone voted, and always sees the result", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m1");
    usePartyStore.getState().markShown("ABCD", "7:pick");
    const vote = { options: [pick(7)], votes_cast: 1, members_total: 2, your_vote: 7 };
    const fetchMock = mockFetch((url) =>
      url.endsWith("/vote/finish")
        ? [200, { party: state({ status: "matched", match: pick(7) }) }]
        : [200, state({ status: "voting", vote })],
    );
    renderAt(null, "/party/ABCD", routes);
    fireEvent.click(await screen.findByRole("button", { name: "Finish vote now" }));
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/party/ABCD/match"));
    expect(fetchMock.mock.calls.some(([u]) => u === "/api/party/ABCD/vote/finish")).toBe(true);
  });

  it("an unknown or expired party ends instead of offering a retry", async () => {
    usePartyStore.getState().join("ABCD", "t1", "m2");
    mockFetch(() => [404, { error: { code: "not_found", message: "Not found" }, request_id: "r" }]);
    renderAt(null, "/party/ABCD", routes);
    expect(await screen.findByText("This party has ended")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
    expect(usePartyStore.getState().parties.ABCD).toBeUndefined();
  });

  it("treats the party code case-insensitively", async () => {
    usePartyStore.getState().join("abcd", "t1", "m1");
    expect(Object.keys(usePartyStore.getState().parties)).toEqual(["ABCD"]);
    const fetchMock = mockFetch((url) => (url.endsWith("/cards") ? [200, { cards: [] }] : [200, state()]));
    renderAt(null, "/party/abcd", routes);
    expect(await screen.findByTestId("party-code")).toHaveTextContent("ABCD");
    expect(String(fetchMock.mock.calls[0]?.[0])).toBe("/api/party/ABCD");
  });
});
