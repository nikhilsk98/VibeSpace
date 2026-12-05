/** Record a "seen it" answer: tonight's session, the deck, and the account when signed in. */
import type { Card, SeenRating } from "@/api/types";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { popTop } from "@/store/deck";
import { useSession } from "@/store/session";

export function answerSeen(card: Pick<Card, "id">, rating: SeenRating | null): void {
  useSession.getState().rateSeen(card.id, rating);
  popTop(card.id);
  if (useAuth.getState().user)
    void getApi()
      .seen(card.id, rating)
      .catch(() => undefined);
}
