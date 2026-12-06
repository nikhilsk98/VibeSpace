/** "How VibeSpace works": four steps, the gesture guide, the data credits and "Show the tutorial again". */
import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { Sheet } from "@/components/Sheet";
import { aboutLine } from "@/lib/format";
import { getApi } from "@/services";
import { useSession } from "@/store/session";
import { useSettings } from "@/store/settings";

export function HowItWorks({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const health = useQuery({
    queryKey: ["api-health"],
    queryFn: () => getApi().health(),
    staleTime: 600_000,
    retry: false,
  });
  const about = aboutLine(health.data);
  const tutorialAgain = () => {
    useSettings.getState().setTutorialSeen(false);
    onClose();
    // the tutorial shows on the deck; without moods the mood check comes first
    navigate(useSession.getState().moods.length ? "/swipe" : "/mood");
  };
  return (
    <Sheet label="How VibeSpace works" onClose={onClose} initialFocus=".cta">
      <h2>How VibeSpace works</h2>
      <ol className="steps">
        <li>
          <b aria-hidden="true">1</b>
          <div>
            <strong>Pick a mood</strong>Tell us how you want to feel tonight, and how you feel right now if
            you like.
          </div>
        </li>
        <li>
          <b aria-hidden="true">2</b>
          <div>
            <strong>Swipe trailers</strong>Each card plays a short trailer. Swipe to tell us what you think.
            <div className="gest">
              <span>→ Like</span>
              <span>← Pass</span>
              <span>↑ Super like</span>
              <span>↓ Seen it</span>
            </div>
          </div>
        </li>
        <li>
          <b aria-hidden="true">3</b>
          <div>
            <strong>We learn your vibe</strong>Our model scores every movie on 12 feelings, like energy, humor
            and hope, from its plot and details. Every swipe sharpens what we show you next.
          </div>
        </li>
        <li>
          <b aria-hidden="true">4</b>
          <div>
            <strong>Get your match</strong>When we&apos;re confident, we reveal the movie that fits your mood
            best, and where you can watch it.
          </div>
        </li>
      </ol>
      <p className="credit">
        Movie data and images from TMDB. Streaming availability by JustWatch. IMDb ratings via OMDb. This
        product uses the TMDB API but is not endorsed or certified by TMDB.
      </p>
      <p className="credit about" data-testid="about-models">
        About: {about ?? "Movie DNA mapping v1"}
      </p>
      <button type="button" className="cta" onClick={onClose}>
        Got it
      </button>
      <button type="button" className="replay" onClick={tutorialAgain}>
        Show the tutorial again
      </button>
    </Sheet>
  );
}
