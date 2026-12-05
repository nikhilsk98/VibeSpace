/**
 * One YouTube player mounted into `host` (privacy-enhanced youtube-nocookie.com, inline, no controls). Starts muted;
 * `state` is "playing" once frames are on screen, "failed" when the player API is blocked, offline or the video
 * cannot play (callers then keep the poster). `window` (seconds) loops [start, start + window) for previews.
 */
import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { ENDED, loadYouTube, PLAYING, type YTPlayer } from "@/lib/youtube";

export type PlayerState = "off" | "loading" | "playing" | "paused" | "failed";

/** No frames this long after asking to play = autoplay was refused; show the play button instead. */
export const START_TIMEOUT_MS = 6000;
const PAUSED = 2;

export function useYouTube({
  host,
  videoId,
  start = 0,
  window: span,
  run,
  muted = true,
  loop = true,
  onTime,
}: {
  host: RefObject<HTMLElement | null>;
  videoId: string | null;
  start?: number;
  window?: number;
  run: boolean;
  muted?: boolean;
  loop?: boolean;
  onTime?: (seconds: number) => void;
}) {
  // the state belongs to one video: a new video (or run turning off) starts from "loading" / "off"
  const key = run && videoId ? `${videoId}:${start}:${span ?? ""}` : null;
  const [current, setCurrent] = useState<{ key: string | null; state: PlayerState }>({
    key: null,
    state: "off",
  });
  const state: PlayerState = key === null ? "off" : current.key === key ? current.state : "loading";
  const [isMuted, setMuted] = useState(muted);
  const player = useRef<YTPlayer | null>(null);
  const onTimeRef = useRef(onTime);
  useEffect(() => {
    onTimeRef.current = onTime;
  }, [onTime]);

  useEffect(() => {
    const el = host.current;
    if (!key || !videoId || !el) return;
    let cancelled = false;
    const setState = (next: PlayerState | ((s: PlayerState) => PlayerState)) =>
      setCurrent((c) => {
        const prev = c.key === key ? c.state : "loading";
        return { key, state: typeof next === "function" ? next(prev) : next };
      });
    let startTimer = 0;
    let tick = 0;
    const mount = document.createElement("div");
    el.appendChild(mount);
    loadYouTube()
      .then((YT) => {
        if (cancelled) return;
        player.current = new YT.Player(mount, {
          host: "https://www.youtube-nocookie.com",
          videoId,
          width: "100%",
          height: "100%",
          playerVars: {
            autoplay: 1,
            mute: 1,
            controls: 0,
            disablekb: 1,
            fs: 0,
            playsinline: 1,
            rel: 0,
            iv_load_policy: 3,
            start,
            ...(span ? { end: start + span } : {}),
            origin: window.location.origin,
          },
          events: {
            onReady: (e) => {
              if (cancelled) return;
              e.target.mute();
              if (!muted) e.target.unMute();
              setMuted(muted);
              e.target.playVideo();
              startTimer = window.setTimeout(() => {
                if (!cancelled) setState((s) => (s === "loading" ? "paused" : s));
              }, START_TIMEOUT_MS);
            },
            onStateChange: (e) => {
              if (cancelled) return;
              if (e.data === PLAYING) {
                window.clearTimeout(startTimer);
                setState("playing");
              } else if (e.data === PAUSED) {
                setState("paused");
              } else if (e.data === ENDED) {
                if (loop) {
                  e.target.seekTo(start, true);
                  e.target.playVideo();
                } else {
                  setState("paused");
                }
              }
            },
            onError: () => {
              if (!cancelled) setState("failed");
            },
          },
        });
        let ended = false;
        tick = window.setInterval(() => {
          const p = player.current;
          if (!p) return;
          const t = Math.max(0, p.getCurrentTime() - start);
          // the preview window is enforced here too (YouTube's `end` is only a hint)
          if (span && t >= span) {
            if (loop) {
              p.seekTo(start, true);
              p.playVideo();
            } else if (!ended) {
              ended = true;
              p.pauseVideo();
              setState("paused");
            }
            onTimeRef.current?.(span);
            return;
          }
          if (span && t < span - 1) ended = false;
          onTimeRef.current?.(t);
        }, 250);
      })
      .catch(() => {
        if (!cancelled) setState("failed");
      });
    return () => {
      cancelled = true;
      window.clearTimeout(startTimer);
      window.clearInterval(tick);
      try {
        player.current?.destroy();
      } catch {
        // the iframe may already be gone
      }
      player.current = null;
      mount.remove();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // pause while the tab is hidden
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === "hidden") player.current?.pauseVideo();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, []);

  const toggle = useCallback(() => {
    const p = player.current;
    if (!p) return;
    if (state === "playing") p.pauseVideo();
    else p.playVideo();
  }, [state]);

  const setSound = useCallback((on: boolean) => {
    const p = player.current;
    if (!p) return;
    if (on) p.unMute();
    else p.mute();
    setMuted(!on);
  }, []);

  const restart = useCallback(() => {
    const p = player.current;
    if (!p) return;
    p.seekTo(start, true);
    p.playVideo();
  }, [start]);

  return { state, muted: isMuted, toggle, setSound, restart };
}
