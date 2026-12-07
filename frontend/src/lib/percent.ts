/**
 * One match % per movie for the night. The score a movie was first shown with (its card in the deck, or the snapshot
 * kept with its swipe) is the one every screen shows; other screens would otherwise re-score it with the swipes made
 * since (a liked movie pulls its own score up). Movies not met tonight show the server's live score. Rankings still use
 * the live scores; this is only about the number on screen.
 */
import { useCallback } from "react";
import type { Card } from "@/api/types";
import { useDeck } from "@/store/deck";
import { useSession, type SwipeRecord } from "@/store/session";

function dealt(id: number, swipes: readonly SwipeRecord[], cards: readonly Card[]): number | undefined {
  return swipes.find((s) => s.id === id)?.card.match_percent ?? cards.find((c) => c.id === id)?.match_percent;
}

/** The % to show for a movie, outside React (effects, API calls). */
export function shownPercent(id: number, live: number): number {
  return dealt(id, useSession.getState().swipes, useDeck.getState().cards) ?? live;
}

/** The same, for components: re-renders when the swipes or the deck change. */
export function useShownPercent(): (id: number, live: number) => number {
  const swipes = useSession((s) => s.swipes);
  const cards = useDeck((s) => s.cards);
  return useCallback((id, live) => dealt(id, swipes, cards) ?? live, [swipes, cards]);
}
