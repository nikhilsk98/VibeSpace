/**
 * The muted trailer behind the top card. Plays automatically when "Play automatically" is on (and the person has
 * not asked for reduced motion); otherwise, or when the browser refuses autoplay, a small chip starts it. When
 * YouTube is blocked or the video cannot play, the poster simply stays.
 */
import { useRef, useState } from "react";
import type { Card } from "@/api/types";
import { REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { useYouTube } from "@/hooks/useYouTube";
import { useSettings } from "@/store/settings";

export function CardTrailer({ card }: { card: Card }) {
  const autoplay = useSettings((s) => s.autoplay);
  const sound = useSettings((s) => s.sound);
  const reduce = useMedia(REDUCED_MOTION);
  const [asked, setAsked] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  const trailer = card.trailer;
  const run = !!trailer && ((autoplay && !reduce) || asked);
  const hasGesture = typeof navigator !== "undefined" && !!navigator.userActivation?.hasBeenActive;
  const { state, toggle } = useYouTube({
    host,
    videoId: trailer?.youtube_key ?? null,
    start: trailer?.start_seconds ?? 0,
    run,
    muted: !(sound && hasGesture),
  });
  if (!trailer) return null;

  const label =
    state === "playing"
      ? sound && hasGesture
        ? "Trailer playing"
        : "Trailer playing, muted"
      : state === "loading"
        ? "Loading trailer"
        : "Play trailer";
  return (
    <>
      <div
        ref={host}
        className={`yt${state === "playing" ? " on" : ""}`}
        data-testid="card-trailer"
        data-state={state}
        aria-hidden="true"
      />
      {state === "failed" ? null : (
        <button
          type="button"
          className="tstatus"
          data-nodrag=""
          aria-label={
            state === "playing" ? `Pause the ${card.title} trailer` : `Play the ${card.title} trailer`
          }
          onClick={() => (run ? toggle() : setAsked(true))}
          disabled={state === "loading"}
        >
          <svg width="10" height="10" viewBox="0 0 24 24" aria-hidden="true" fill="currentColor">
            {state === "playing" ? <path d="M6 4h4v16H6zM14 4h4v16h-4z" /> : <path d="M8 5v14l11-7z" />}
          </svg>
          {label}
        </button>
      )}
    </>
  );
}
