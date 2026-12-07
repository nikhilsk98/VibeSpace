/** What a swipe does: record it, log the event, sync it when signed in, refill / re-rank the deck, auto-reveal. */
import { useCallback, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import type { Card } from "@/api/types";
import { meterView } from "@/lib/meter";
import { queueSwipe, unqueueSwipe } from "@/lib/swipeSync";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { popTop, pushTop, refill, useDeck } from "@/store/deck";
import { useSession, type Action } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

export function useSwipeController() {
  const navigate = useNavigate();
  const signedIn = useAuth((s) => !!s.user);
  const moods = useSession((s) => s.moods);
  const feeling = useSession((s) => s.feeling);
  const seed = useSession((s) => s.seedMovieId);
  const sessionId = useSession((s) => s.sessionId);
  const services = useSettings((s) => s.services);

  // a new deck whenever the mood, the feeling, the seed or the services change
  useEffect(() => {
    useSession.getState().expireIfIdle();
    void refill();
  }, [moods, feeling, seed, sessionId, services]);

  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  // reveal the match once (per evening) when the meter says it's ready and something was liked
  const revealIfReady = useCallback((): boolean => {
    const s = useSession.getState();
    if (!mounted.current || s.autoRevealed) return false;
    if (!s.swipes.some((x) => x.action === "like" || x.action === "superlike")) return false;
    if (!meterView(s.swipes, useDeck.getState().meter).ready) return false;
    s.setAutoRevealed(true);
    navigate("/match");
    return true;
  }, [navigate]);

  const onSwipe = useCallback(
    (card: Card, action: Action) => {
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
      const liked = action === "like" || action === "superlike";
      // an older API: the local likes count decides at once; a newer one: its meter decides after the refill
      if (liked && !useDeck.getState().meter && revealIfReady()) return;
      void refill(liked ? { rerank: true, keep: 1 } : {}).then(() => {
        if (useDeck.getState().meter) revealIfReady();
      });
    },
    [revealIfReady, signedIn],
  );

  const onUndo = useCallback(() => {
    const record = useSession.getState().undo();
    if (!record) return;
    pushTop(record.card);
    if (signedIn) unqueueSwipe(record.id);
    useUi.getState().showToast(`Undid ${record.card.title}`);
  }, [signedIn]);

  const onOpen = useCallback((card: Card) => navigate(`/movie/${card.id}-${card.slug}`), [navigate]);

  return { onSwipe, onUndo, onOpen, deck: useDeck };
}
