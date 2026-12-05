/**
 * Client-side deck state: the queue of upcoming cards per session or room. Swipes remove the top card at once
 * (optimistic); the server's next cards then replace the cards behind the visible top card (which stays put,
 * so the card the user is looking at never changes under them), minus anything already swiped.
 */
import { create } from "zustand";
import type { Card, SwipeAction } from "@/api/types";

export interface SwipeRecord {
  movieId: number;
  action: SwipeAction;
}

interface Deck {
  queue: Card[];
  swiped: SwipeRecord[];
}

interface DeckState {
  decks: Record<string, Deck>;
  setCards(deckId: string, cards: Card[]): void;
  /** Optimistically remove the top card; returns it (or undefined if the deck is empty). */
  swipeTop(deckId: string, action: SwipeAction): Card | undefined;
  /** Keep the visible top card and replace the rest with the server's next cards, skipping swiped movies. */
  receiveNext(deckId: string, next: Card[]): void;
  /** Put a card back on top after a failed swipe request. */
  undo(deckId: string, card: Card): void;
}

const empty: Deck = { queue: [], swiped: [] };

export const useDeckStore = create<DeckState>((set, get) => ({
  decks: {},
  setCards: (deckId, cards) =>
    set((s) => {
      const deck = s.decks[deckId] ?? empty;
      const seen = new Set(deck.swiped.map((r) => r.movieId));
      return {
        decks: { ...s.decks, [deckId]: { ...deck, queue: cards.filter((c) => !seen.has(c.movie_id)) } },
      };
    }),
  swipeTop: (deckId, action) => {
    const deck = get().decks[deckId] ?? empty;
    const [top, ...rest] = deck.queue;
    if (!top) return undefined;
    set((s) => ({
      decks: {
        ...s.decks,
        [deckId]: { queue: rest, swiped: [...deck.swiped, { movieId: top.movie_id, action }] },
      },
    }));
    return top;
  },
  receiveNext: (deckId, next) => {
    const top = get().decks[deckId]?.queue[0];
    get().setCards(deckId, top ? [top, ...next.filter((c) => c.movie_id !== top.movie_id)] : next);
  },
  undo: (deckId, card) =>
    set((s) => {
      const deck = s.decks[deckId] ?? empty;
      return {
        decks: {
          ...s.decks,
          [deckId]: {
            queue: [card, ...deck.queue.filter((c) => c.movie_id !== card.movie_id)],
            swiped: deck.swiped.filter((r) => r.movieId !== card.movie_id),
          },
        },
      };
    }),
}));

export const EMPTY_DECK = empty;
