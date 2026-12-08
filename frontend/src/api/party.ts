/**
 * Watch party (group swipe) API: hand-written types and a small fetch helper. Every call but create/join carries the
 * member's `X-Party-Token`. Errors use the API's error model and throw the app's `ApiError`.
 */
import { ApiError, requestId } from "./client";
import type { Card, FeelingId, MoodId } from "./types";
import { usePartyStore } from "@/store/party";
import type { Action } from "@/store/session";

export interface PartyMember {
  id: string;
  name: string;
  swipes: number;
  likes: number;
  is_host: boolean;
  is_you: boolean;
}

export interface PartyMatch {
  movie: Card;
  group_percent: number;
  everyone_liked: boolean;
  members: { id: string; name: string; percent: number; action: Action | null }[];
  /** false = a compromise (someone is under 50% or passed it); absent on older APIs = perfect */
  perfect?: boolean;
  /** true when the group picked it in a quick vote */
  vote_winner?: boolean;
}

export interface PartyVote {
  options: PartyMatch[];
  votes_cast: number;
  members_total: number;
  your_vote: number | null;
}

export interface PartyState {
  code: string;
  moods: MoodId[];
  feeling: FeelingId | null;
  status: "open" | "matched" | "voting" | "closed";
  host_member_id: string;
  you: string;
  members: PartyMember[];
  match: PartyMatch | null;
  runners_up: PartyMatch[];
  taste_gap?: "close" | "far" | null;
  suggest_reveal?: boolean;
  vote?: PartyVote | null;
}

/** A party card: the same card as /api/recommendations plus the names of the other members who liked it. */
export type PartyCard = Card & { liked_by: string[]; bridge?: boolean };

export interface PartyJoined {
  code: string;
  token: string;
  member_id: string;
  party: PartyState;
}

export interface CreatePartyBody {
  moods: MoodId[];
  feeling?: FeelingId | null;
  name: string;
  services?: number[];
}

async function call<T>(method: "GET" | "POST", path: string, body?: unknown, token?: string): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json", "X-Request-ID": requestId() };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers["X-Party-Token"] = token;
  let res: Response;
  try {
    res = await fetch(path, {
      method,
      headers,
      credentials: "same-origin",
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "offline", "You seem to be offline. Check your connection and try again.");
  }
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = null;
  }
  if (!res.ok) {
    const e = (parsed as { error?: { code?: unknown; message?: unknown } } | null)?.error;
    throw new ApiError(
      res.status,
      typeof e?.code === "string" ? e.code : res.status >= 500 ? "unavailable" : "error",
      typeof e?.message === "string" && e.message ? e.message : `Request failed (${res.status})`,
    );
  }
  return parsed as T;
}

const enc = (code: string) => `/api/party/${encodeURIComponent(code)}`;

export const partyApi = {
  create: (body: CreatePartyBody) => call<PartyJoined>("POST", "/api/party", body),
  join: (code: string, name: string) => call<PartyJoined>("POST", `${enc(code)}/join`, { name }),
  get: (code: string, token: string) => call<PartyState>("GET", enc(code), undefined, token),
  cards: (code: string, token: string, queued: number[], count = 10) =>
    call<{ cards: PartyCard[] }>("POST", `${enc(code)}/cards`, { count, queued }, token),
  swipe: (code: string, token: string, movieId: number, action: Action) =>
    call<{ party: PartyState }>("POST", `${enc(code)}/swipes`, { movie_id: movieId, action }, token),
  reveal: (code: string, token: string) =>
    call<{ party: PartyState }>("POST", `${enc(code)}/reveal`, undefined, token),
  startVote: (code: string, token: string) =>
    call<{ party: PartyState }>("POST", `${enc(code)}/vote/start`, undefined, token),
  vote: (code: string, token: string, movieId: number) =>
    call<{ party: PartyState }>("POST", `${enc(code)}/vote`, { movie_id: movieId }, token),
  finishVote: (code: string, token: string) =>
    call<{ party: PartyState }>("POST", `${enc(code)}/vote/finish`, undefined, token),
  leave: (code: string, token: string) =>
    call<{ party: PartyState } | null>("POST", `${enc(code)}/leave`, undefined, token),
  undo: (code: string, token: string) =>
    call<{ movie_id: number; party: PartyState }>("POST", `${enc(code)}/undo`, undefined, token),
  close: (code: string, token: string) =>
    call<{ party: PartyState }>("POST", `${enc(code)}/close`, undefined, token),
};

/** True when an error says the party was ended by the host. */
export function isClosed(e: unknown): boolean {
  return e instanceof ApiError && e.code === "party_closed";
}

/** True when a stored party is unknown to the server (expired or never existed). */
export function isGone(e: unknown): boolean {
  return e instanceof ApiError && e.status === 404 && e.code === "not_found";
}

/** Party codes are case-insensitive: /party/abc123 and /party/ABC123 are the same party. */
export function normCode(code: string | undefined): string {
  return (code ?? "").trim().toUpperCase();
}

/** The key of a match this device already showed: a vote winner is a new match even for the same movie. */
export function matchKey(m: PartyMatch): string {
  return `${m.movie.id}:${m.vote_winner ? "vote" : "pick"}`;
}

/** Host-only action errors as a short line. */
export function hostErrorText(e: unknown): string {
  if (e instanceof ApiError && e.status === 404) return "Like a few movies first";
  if (e instanceof ApiError && e.status === 403) return "Only the host can do that";
  return e instanceof Error ? e.message : "Something went wrong";
}

/** A friendly line for a create/join failure. */
export function partyErrorText(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.status === 404) return "No party with that code. Check the link and try again.";
    if (e.code === "party_full") return "This party is full (8 people max).";
    if (e.code === "party_closed") return "This party has ended.";
    return e.message;
  }
  return "Something went wrong. Try again.";
}

/** "Nisha", "Nisha and Anuj", "Nisha, Anuj and Sam" */
export function namesText(names: readonly string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

/** The link that opens the join screen of a party. */
export function inviteLink(code: string): string {
  return `${window.location.origin}/party/${encodeURIComponent(code)}`;
}

/** Leave the party on the server (errors ignored: the host cannot leave, an old party is gone) and forget it here. */
export async function leaveParty(code: string, token: string, then: () => void): Promise<void> {
  await partyApi.leave(code, token).catch(() => undefined);
  then(); // e.g. navigate away first: forgetting the token re-renders the party page as the join screen
  usePartyStore.getState().leave(code);
}
