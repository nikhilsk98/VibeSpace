/** What a swipe does: record it, log the event, sync it when signed in, refill / re-rank the deck, auto-reveal. */
import { useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import type { Card } from "@/api/types";
import { queueSwipe, unqueueSwipe } from "@/lib/swipeSync";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { popTop, pushTop, refill, useDeck } from "@/store/deck";
import { METER_READY, meterPercent, useSession, type Action } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

/** Swipe a card (the deck, or the details page opened from the top card). Returns true when the like revealed the
 *  match (the app is already on its way to /match). */
export function useSwipeAction() {
  const navigate = useNavigate();
  const signedIn = useAuth((s) => !!s.user);
  return useCallback(
    (card: Card, action: Action): boolean => {
      const s = useSession.getState();
      const position = s.swipes.length;
      s.swipe(card, action, position);
      popTop(card.id);
      void getApi()
        .event({
          session_id: s.sessionId,
          moods: s.moods.length ? s.moods : ["cozy"],
          feeling: s.feeling,
          movie_id: card.id,
          action,
          position,
          match_percent: card.match_percent,
        })
        .catch(() => undefined);
      if (signedIn) {
        if (action === "seen")
          void getApi()
            .seen(card.id, null)
            .catch(() => undefined);
        else queueSwipe({ movie_id: card.id, action }, s.moods, s.feeling);
      }
      if (action === "seen") useUi.getState().openSeen(card);
      if (action === "like" || action === "superlike") {
        const after = useSession.getState();
        if (meterPercent(after.swipes) >= METER_READY && !after.autoRevealed) {
          after.setAutoRevealed(true);
          navigate("/match");
          return true;
        }
        void refill({ rerank: true, keep: 1 });
      } else {
        void refill();
      }
      return false;
    },
    [navigate, signedIn],
  );
}

/** Where the details page was opened from: the deck's top card gets the swipe actions there too. */
export interface DetailsState {
  fromDeck?: boolean;
}

export function useSwipeController() {
  const navigate = useNavigate();
  const signedIn = useAuth((s) => !!s.user);
  const moods = useSession((s) => s.moods);
  const feeling = useSession((s) => s.feeling);
  const seed = useSession((s) => s.seedMovieId);
  const sessionId = useSession((s) => s.sessionId);
  const services = useSettings((s) => s.services);
  const onSwipe = useSwipeAction();

  // a new deck whenever the mood, the feeling, the seed or the services change
  useEffect(() => {
    useSession.getState().expireIfIdle();
    void refill();
  }, [moods, feeling, seed, sessionId, services]);

  const onUndo = useCallback(() => {
    const record = useSession.getState().undo();
    if (!record) return;
    pushTop(record.card);
    if (signedIn) unqueueSwipe(record.id);
    useUi.getState().showToast(`Undid ${record.card.title}`);
  }, [signedIn]);

  const onOpen = useCallback(
    (card: Card) =>
      navigate(`/movie/${card.id}-${card.slug}`, { state: { fromDeck: true } satisfies DetailsState }),
    [navigate],
  );

  return { onSwipe, onUndo, onOpen, deck: useDeck };
}
