/**
 * Tonight's session, kept in localStorage (guests are stateless on the server: the browser sends this state with
 * every request). Swipes keep a snapshot of their card so Tonight and undo work offline.
 *
 * The session belongs to `owner`: null for a guest night, else the uid of the account it was made for. Only a guest
 * night is ever sent to an account at sign-in; a night that belongs to another account is wiped, never shown or sent
 * (see `lib/account`).
 */
import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  Card,
  FeelingId,
  MatchResponse,
  MoodId,
  SeenAnswer,
  SeenRating,
  SessionState,
} from "@/api/types";

export type Action = "like" | "superlike" | "pass" | "seen";
export interface SwipeRecord {
  id: number;
  action: Action;
  at: number;
  card: Card;
  position: number;
}
export interface TonightMatch {
  result: MatchResponse;
  moods: MoodId[];
  at: number;
  /** likes + super likes when it was computed (more likes since then = compute again) */
  likes?: number;
}

/** A session ends after this long without a swipe (a new evening starts fresh). */
export const SESSION_IDLE_MS = 12 * 60 * 60 * 1000;
export const METER_READY = 75;
/** Most ids remembered from earlier evenings (the API accepts up to 1000). */
export const EARLIER_MAX = 1000;

export interface SessionData {
  sessionId: string;
  moods: MoodId[];
  feeling: FeelingId | null;
  seedMovieId: number | null;
  seedTitle: string | null;
  swipes: SwipeRecord[];
  seen: SeenAnswer[];
  match: TonightMatch | null;
  autoRevealed: boolean;
  /** Who this night belongs to: null = a guest, else the account's uid. */
  owner: string | null;
  lastActive: number;
  /** Movies never suggested again, sent as `exclude`: earlier evenings (swiped, seen or matched) and earlier rounds
   *  tonight (before "keep swiping" after a match). */
  earlier: number[];
}

export interface SessionStore extends SessionData {
  setMoods(moods: MoodId[]): void;
  setFeeling(feeling: FeelingId | null): void;
  setSeed(card: { id: number; title: string } | null): void;
  swipe(card: Card, action: Action, position: number): void;
  undo(): SwipeRecord | null;
  rateSeen(movieId: number, rating: SeenRating | null): void;
  setMatch(match: TonightMatch | null): void;
  setAutoRevealed(value: boolean): void;
  setOwner(uid: string | null): void;
  /** Everything gone (tonight, seen answers, match and earlier evenings): a new night for `owner`. */
  resetFor(owner: string | null): void;
  clearTonight(): void;
  /** After a match: a new round with the same mood. The meter and liked list start over, tonight's match and the
   *  seen-it answers stay, and this round's movies are never dealt again. */
  newRound(): void;
  expireIfIdle(now?: number): void;
}

function newSessionId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `s-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function freshSession(): SessionData {
  return {
    sessionId: newSessionId(),
    moods: [],
    feeling: null,
    seedMovieId: null,
    seedTitle: null,
    swipes: [],
    seen: [],
    match: null,
    autoRevealed: false,
    owner: null,
    lastActive: Date.now(),
    earlier: [],
  };
}

/** `earlier` plus the movies of the evening that is ending (newest kept when over EARLIER_MAX). */
export function carryOver(
  s: Pick<SessionData, "earlier" | "swipes" | "seen" | "match">,
  seenOnly = false,
): number[] {
  const ids = seenOnly
    ? s.seen.map((x) => x.id)
    : [
        ...s.swipes.map((x) => x.id),
        ...s.seen.map((x) => x.id),
        ...(s.match ? [s.match.result.movie.id] : []),
      ];
  const merged = [...(s.earlier ?? []).filter((m) => !ids.includes(m)), ...ids];
  return [...new Set(merged)].slice(-EARLIER_MAX);
}

export const useSession = create<SessionStore>()(
  persist(
    (set, get) => ({
      ...freshSession(),
      setMoods: (moods) => {
        const s = get();
        // A different mood is a new evening: tonight's swipes, seen answers and match belong to the old one.
        if ((s.swipes.length || s.seen.length) && !sameMoods(s.moods, moods)) {
          set({
            ...freshSession(),
            moods,
            feeling: s.feeling,
            owner: s.owner,
            earlier: carryOver(s),
          });
          return;
        }
        set({ moods, lastActive: Date.now() });
      },
      setFeeling: (feeling) => set({ feeling }),
      setSeed: (card) => set({ seedMovieId: card?.id ?? null, seedTitle: card?.title ?? null }),
      swipe: (card, action, position) =>
        set((s) => ({
          swipes: [
            ...s.swipes.filter((r) => r.id !== card.id),
            { id: card.id, action, at: Date.now(), card, position },
          ],
          seen:
            action === "seen" && !s.seen.some((x) => x.id === card.id)
              ? [...s.seen, { id: card.id, rating: null }]
              : s.seen,
          lastActive: Date.now(),
        })),
      undo: () => {
        const last = get().swipes.at(-1);
        if (!last) return null;
        set((s) => ({
          swipes: s.swipes.slice(0, -1),
          seen: last.action === "seen" ? s.seen.filter((x) => x.id !== last.id) : s.seen,
        }));
        return last;
      },
      rateSeen: (movieId, rating) =>
        set((s) => ({
          seen: [...s.seen.filter((x) => x.id !== movieId), { id: movieId, rating }],
        })),
      setMatch: (match) => set({ match }),
      setAutoRevealed: (autoRevealed) => set({ autoRevealed }),
      setOwner: (owner) => set({ owner }),
      resetFor: (owner) => set({ ...freshSession(), owner }),
      // Starting tonight over brings the swipes back, but a movie marked "seen it" stays seen.
      clearTonight: () =>
        set({
          ...freshSession(),
          moods: get().moods,
          feeling: get().feeling,
          owner: get().owner,
          earlier: carryOver(get(), true),
        }),
      newRound: () =>
        set((s) => {
          // tonight's match keeps the live % it was revealed with (the result already holds it)
          const match = s.match;
          const played = s.swipes.filter((r) => r.action !== "seen").map((r) => r.id);
          return {
            sessionId: newSessionId(),
            swipes: s.swipes.filter((r) => r.action === "seen"),
            earlier: [...new Set([...s.earlier.filter((m) => !played.includes(m)), ...played])].slice(
              -EARLIER_MAX,
            ),
            match,
            autoRevealed: false,
            lastActive: Date.now(),
          };
        }),
      expireIfIdle: (now = Date.now()) => {
        if (get().swipes.length && now - get().lastActive > SESSION_IDLE_MS) {
          set({
            ...freshSession(),
            moods: get().moods,
            feeling: get().feeling,
            owner: get().owner,
            earlier: carryOver(get()),
          });
        }
      },
    }),
    {
      name: "vibespace-session",
      version: 2,
      // v1 kept `syncedUid` (the account the night was last sent to): that account owns it, so a device that still
      // holds an older account's night wipes it when someone else signs in instead of sending it to them
      migrate: (persisted, version) => {
        const old = (persisted ?? {}) as Partial<SessionData> & { syncedUid?: string | null };
        if (version < 2) {
          const { syncedUid, ...rest } = old;
          return { ...rest, owner: syncedUid ?? null } as SessionStore;
        }
        return old as SessionStore;
      },
    },
  ),
);

/** True when both lists hold the same moods, in any order. */
export function sameMoods(a: readonly MoodId[], b: readonly MoodId[]): boolean {
  return a.length === b.length && a.every((m) => b.includes(m));
}

/** Movie ids by action. */
export function idsOf(swipes: readonly SwipeRecord[], action: Action): number[] {
  return swipes.filter((s) => s.action === action).map((s) => s.id);
}

/** likes x4 + super likes x8, capped at 100 (same as the API's meter). */
export function meterPercent(swipes: readonly SwipeRecord[]): number {
  let total = 0;
  for (const s of swipes) total += s.action === "like" ? 4 : s.action === "superlike" ? 8 : 0;
  return Math.min(100, total);
}

/** The request body for this session (moods default to the API's neutral mix when none are picked). */
export function sessionState(
  data: Pick<SessionData, "moods" | "feeling" | "swipes" | "seen" | "seedMovieId"> & { earlier?: number[] },
  services: readonly number[],
): SessionState {
  const state: SessionState = {
    moods: data.moods.length ? [...data.moods] : ["cozy"],
    services: [...services],
    liked: idsOf(data.swipes, "like"),
    superliked: idsOf(data.swipes, "superlike"),
    passed: idsOf(data.swipes, "pass"),
    seen: data.seen.map((s) => ({ id: s.id, rating: s.rating ?? null })),
  };
  if (data.feeling) state.feeling = data.feeling;
  if (data.seedMovieId) state.seed_movie_id = data.seedMovieId;
  if (data.earlier?.length) state.exclude = [...data.earlier];
  return state;
}
