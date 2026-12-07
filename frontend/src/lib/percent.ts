/**
 * One match % per movie for the night. Tonight's match and its runners-up show the live % the server computed from the
 * whole session when the match was revealed (the number on the match screen, which its "why" sentence explains). Any
 * other movie shows the score it was first shown with (its card in the deck, or the snapshot kept with its swipe):
 * other screens would otherwise re-score it with the swipes made since. Movies not met tonight show the server's live
 * score. Rankings still use the live scores; this is only about the number on screen.
 */
import { useCallback } from "react";
import type { Card } from "@/api/types";
import { useDeck } from "@/store/deck";
import { useSession, type SwipeRecord, type TonightMatch } from "@/store/session";

/** The % a movie had in tonight's match (the match or a runner-up), as revealed. */
export function revealedPercent(id: number, match: TonightMatch | null): number | undefined {
  if (!match) return undefined;
  const { movie, runners_up } = match.result;
  if (movie.id === id) return match.result.match_percent;
  return runners_up.find((c) => c.id === id)?.match_percent;
}

function dealt(
  id: number,
  swipes: readonly SwipeRecord[],
  cards: readonly Card[],
  match: TonightMatch | null,
): number | undefined {
  return (
    revealedPercent(id, match) ??
    swipes.find((s) => s.id === id)?.card.match_percent ??
    cards.find((c) => c.id === id)?.match_percent
  );
}

/** The % to show for a movie, outside React (effects, API calls). */
export function shownPercent(id: number, live: number): number {
  const s = useSession.getState();
  return dealt(id, s.swipes, useDeck.getState().cards, s.match) ?? live;
}

/** The same, for components: re-renders when the swipes, the deck or tonight's match change. */
export function useShownPercent(): (id: number, live: number) => number {
  const swipes = useSession((s) => s.swipes);
  const cards = useDeck((s) => s.cards);
  const match = useSession((s) => s.match);
  return useCallback((id, live) => dealt(id, swipes, cards, match) ?? live, [swipes, cards, match]);
}
