import { useCallback, useEffect } from "react";
import { Link, useParams } from "react-router-dom";
import type { SwipeAction } from "@/api/types";
import { ErrorState, Loading } from "@/components/States";
import { SwipeDeck } from "@/components/SwipeDeck";
import { useSessionCards, useSwipe } from "@/hooks/api";
import { EMPTY_DECK, useDeckStore } from "@/store/deck";

export default function DeckPage() {
  const { sessionId = "" } = useParams();
  const deck = useDeckStore((s) => s.decks[sessionId] ?? EMPTY_DECK);
  const { setCards, swipeTop, receiveNext, undo } = useDeckStore();
  const known = sessionId in useDeckStore.getState().decks;
  const cards = useSessionCards(sessionId, !known);
  const swipe = useSwipe(sessionId);

  useEffect(() => {
    if (cards.data) setCards(sessionId, cards.data.cards);
  }, [cards.data, sessionId, setCards]);

  const onSwipe = useCallback(
    (action: SwipeAction) => {
      const card = swipeTop(sessionId, action);
      if (!card) return;
      swipe.mutate(
        { movieId: card.movie_id, action },
        { onSuccess: (res) => receiveNext(sessionId, res.next_cards), onError: () => undo(sessionId, card) },
      );
    },
    [sessionId, swipe, swipeTop, receiveNext, undo],
  );

  if (!known && cards.isPending) return <Loading label="Loading your deck" />;
  if (!known && cards.isError) return <ErrorState error={cards.error} onRetry={() => void cards.refetch()} />;

  const liked = deck.swiped.filter((s) => s.action !== "skip").length;
  return (
    <div className="space-y-4">
      <div className="flex items-baseline justify-between">
        <h1 className="text-2xl font-bold">Your deck</h1>
        <p className="text-sm text-slate-600 dark:text-slate-300" aria-live="polite">
          {deck.swiped.length} swiped · {liked} liked ·{" "}
          <Link to="/profile" className="font-semibold text-violet-700 underline dark:text-violet-300">
            see likes
          </Link>
        </p>
      </div>
      {swipe.isError && <ErrorState error={swipe.error} />}
      <SwipeDeck
        cards={deck.queue}
        onSwipe={onSwipe}
        busy={swipe.isPending}
        emptyMessage="Pick another mood for a fresh deck."
      />
    </div>
  );
}
