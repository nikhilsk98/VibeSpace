/**
 * The cards waiting in the deck. Refilled from /api/recommendations whenever fewer than `LOW_WATER` are left; after a
 * like or super like everything behind the next card is re-ranked so the deck follows the session. A response that
 * arrives after a newer request (or after the mood changed) is dropped. The queue is kept for the browser tab
 * (sessionStorage) with its key, so a reload shows the same card on top; a different mood, feeling, seed, services or
 * session starts a new deck as before.
 */
import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { Card } from "@/api/types";
import { getApi } from "@/services";
import { sessionState, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";

export const LOW_WATER = 3;
export const BATCH = 6;

export interface DeckState {
  key: string;
  cards: Card[];
  loading: boolean;
  error: string | null;
  exhausted: boolean;
  generation: number;
}

export const useDeck = create<DeckState>()(
  persist(
    (): DeckState => ({
      key: "",
      cards: [],
      loading: false,
      error: null,
      exhausted: false,
      generation: 0,
    }),
    {
      name: "vibespace-deck",
      version: 1,
      storage: createJSONStorage(() => sessionStorage),
      partialize: (s) => ({ key: s.key, cards: s.cards }),
      // never bring back a card that was already swiped (e.g. in another tab)
      merge: (saved, current) => {
        const { key = "", cards = [] } = (saved ?? {}) as Partial<Pick<DeckState, "key" | "cards">>;
        const swiped = new Set(useSession.getState().swipes.map((s) => s.id));
        return { ...current, key, cards: cards.filter((c) => !swiped.has(c.id)) };
      },
    },
  ),
);

/** What the deck depends on: a change starts a new deck. */
export function deckKey(): string {
  const s = useSession.getState();
  // services sorted: the same services in another order (e.g. from the account) keep the deck
  const services = [...useSettings.getState().services].sort((a, b) => a - b);
  return JSON.stringify([s.sessionId, s.moods, s.feeling, s.seedMovieId, services]);
}

/** Load more cards (`rerank`: keep only the next `keep` cards and fetch fresh ones behind them). */
export async function refill({
  rerank = false,
  keep = 1,
}: { rerank?: boolean; keep?: number } = {}): Promise<void> {
  const key = deckKey();
  const start = useDeck.getState();
  if (start.key !== key) {
    useDeck.setState({ key, cards: [], error: null, exhausted: false });
  } else if (rerank) {
    useDeck.setState({ cards: start.cards.slice(0, keep), exhausted: false });
  } else if (start.loading || start.exhausted || start.error || start.cards.length >= LOW_WATER) {
    return;
  }
  const generation = useDeck.getState().generation + 1;
  const queued = useDeck.getState().cards;
  useDeck.setState({ generation, loading: true, error: null });
  try {
    const res = await getApi().recommendations({
      ...sessionState(useSession.getState(), useSettings.getState().services),
      count: BATCH,
      queued: queued.map((c) => c.id),
    });
    const now = useDeck.getState();
    if (now.generation !== generation || now.key !== key) return;
    const have = new Set(now.cards.map((c) => c.id));
    const fresh = res.cards.filter((c) => !have.has(c.id));
    useDeck.setState({ cards: [...now.cards, ...fresh], loading: false, exhausted: fresh.length === 0 });
  } catch {
    if (useDeck.getState().generation !== generation) return;
    useDeck.setState({ loading: false, error: "We couldn't load more movies." });
  }
}

/** Take the top card off the deck. */
export function popTop(id: number): void {
  useDeck.setState((s) => ({ cards: s.cards.filter((c) => c.id !== id) }));
}

/** Put a card back on top (undo). */
export function pushTop(card: Card): void {
  useDeck.setState((s) => ({ cards: [card, ...s.cards.filter((c) => c.id !== card.id)] }));
}

export function retry(): Promise<void> {
  useDeck.setState({ error: null, exhausted: false });
  return refill();
}
