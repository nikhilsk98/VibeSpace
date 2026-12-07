/**
 * The muted trailer behind the top card. Plays automatically when "Play automatically" is on (and the person has
 * not asked for reduced motion); otherwise, or when the browser refuses autoplay, a small chip starts it. When
 * YouTube is blocked or the video cannot play, the poster simply stays.
 * A sound button sits next to the chip; turning sound on keeps it on for the next cards of this visit.
 */
import { useEffect, useRef, useState } from "react";
import type { Card } from "@/api/types";
import { Icon } from "@/components/Icons";
import { REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { useYouTube } from "@/hooks/useYouTube";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

/** True once the browser is idle (at most 2 s), so the player never competes with the first paint and taps. */
function useIdle(): boolean {
  const [idle, setIdle] = useState(false);
  useEffect(() => {
    if (typeof window.requestIdleCallback !== "function") {
      const t = window.setTimeout(() => setIdle(true), 0);
      return () => window.clearTimeout(t);
    }
    const id = window.requestIdleCallback(() => setIdle(true), { timeout: 2000 });
    return () => window.cancelIdleCallback(id);
  }, []);
  return idle;
}

export function CardTrailer({ card }: { card: Card }) {
  const autoplay = useSettings((s) => s.autoplay);
  const soundSetting = useSettings((s) => s.sound);
  const cardSound = useUi((s) => s.cardSound);
  const setCardSound = useUi((s) => s.setCardSound);
  const sound = cardSound ?? soundSetting;
  const reduce = useMedia(REDUCED_MOTION);
  const [asked, setAsked] = useState(false);
  const idle = useIdle();
  const host = useRef<HTMLDivElement>(null);
  const trailer = card.trailer;
  const run = !!trailer && ((autoplay && !reduce && idle) || asked);
  const hasGesture = typeof navigator !== "undefined" && !!navigator.userActivation?.hasBeenActive;
  const { state, toggle, muted, setSound } = useYouTube({
    host,
    videoId: trailer?.youtube_key ?? null,
    start: trailer?.start_seconds ?? 0,
    run,
    muted: !(sound && hasGesture),
  });
  if (!trailer) return null;

  const label =
    state === "playing"
      ? !muted
        ? "Trailer playing"
        : "Trailer playing, muted"
      : state === "loading"
        ? "Loading trailer"
        : "Play trailer";
  const chip = (
    <button
      type="button"
      className="tstatus"
      data-nodrag=""
      onClick={() => (run ? toggle() : setAsked(true))}
      disabled={state === "loading"}
      // one label for screen readers: what is shown, then what the button does (no stray commas)
      aria-label={
        state === "playing" ? `${label}. Pause the ${card.title} trailer` : `${label} for ${card.title}`
      }
    >
      <svg width="10" height="10" viewBox="0 0 24 24" aria-hidden="true" fill="currentColor">
        {state === "playing" ? <path d="M6 4h4v16H6zM14 4h4v16h-4z" /> : <path d="M8 5v14l11-7z" />}
      </svg>
      {label}
    </button>
  );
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
        <div className="tctl">
          {chip}
          {run && (state === "playing" || state === "paused") ? (
            <button
              type="button"
              className="tsound"
              data-nodrag=""
              aria-label={
                muted
                  ? `Turn sound on for the ${card.title} trailer`
                  : `Turn sound off for the ${card.title} trailer`
              }
              aria-pressed={!muted}
              onClick={() => {
                setSound(muted);
                setCardSound(muted);
              }}
            >
              <Icon name={muted ? "mute" : "sound"} />
            </button>
          ) : null}
        </div>
      )}
    </>
  );
}
