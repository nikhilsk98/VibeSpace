/**
 * Page 5: "Seen it" (bottom sheet on phones, small modal on laptops). Loved it / Not for me teach the app your
 * taste; Rate later keeps the answer open. Either way the movie never shows again tonight.
 */
import type { SeenRating } from "@/api/types";
import { Icon } from "@/components/Icons";
import { Sheet } from "@/components/Sheet";
import { answerSeen } from "@/lib/seen";
import { useUi } from "@/store/ui";

const REPLY: Record<SeenRating | "later", string> = {
  loved: "Loved it. We'll find more like it.",
  not_for_me: "Got it. We'll steer away from this.",
  later: "Saved for later. You can rate it from Matches.",
};

export function SeenSheet() {
  const card = useUi((s) => s.seenCard);
  if (!card) return null;
  const close = () => useUi.getState().openSeen(null);
  const answer = (rating: SeenRating | null) => {
    answerSeen(card, rating);
    useUi.getState().showToast(REPLY[rating ?? "later"]);
    close();
  };
  return (
    <Sheet label={`Seen it: ${card.title}`} onClose={() => answer(null)} initialFocus=".s5b.love">
      <div className="s5head">
        <div className="s5poster">{card.poster_url ? <img src={card.poster_url} alt="" /> : null}</div>
        <div>
          <small>SEEN IT</small>
          <h2>{card.title}</h2>
          <p>How was it?</p>
        </div>
      </div>
      <div className="s5btns">
        <button type="button" className="s5b love" onClick={() => answer("loved")}>
          <Icon name="heart" />
          Loved it
        </button>
        <button type="button" className="s5b nope" onClick={() => answer("not_for_me")}>
          <Icon name="x" />
          Not for me
        </button>
      </div>
      <button type="button" className="s5later" onClick={() => answer(null)}>
        Rate later
      </button>
    </Sheet>
  );
}
