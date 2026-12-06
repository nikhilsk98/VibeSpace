/**
 * First-time swipe tutorial, hands-on: a demo card for each swipe (right like, left pass, up super like, down seen it).
 * A ghost hand (phones) or mouse cursor with the arrow key (laptops) shows the move on the card; the person then does
 * it themselves: drag the card (or press the arrow key) the right way and it flies off with its stamp and the next
 * one comes; the wrong way and it springs back with a hint. Skip or Start swiping at any time; shown once.
 * Reduced motion: nothing animates, the direction is spelled out instead.
 */
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { LAPTOP, REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { dirOf, type Dir } from "@/lib/swipe";

const STEPS = [
  {
    dir: "r",
    title: "Swipe right to like",
    text: "We'll show you more movies like it.",
    key: "→",
    label: "Like",
    way: "right",
    lapTitle: "Press → to like",
    lapText: "Or drag the card right. We'll show you more movies like it.",
    color: "var(--main)",
    stamp: "LIKE",
  },
  {
    dir: "l",
    title: "Swipe left to pass",
    text: "Not your vibe? It goes away.",
    key: "←",
    label: "Pass",
    way: "left",
    lapTitle: "Press ← to pass",
    lapText: "Or drag it left. Not your vibe? It goes away.",
    color: "var(--pass)",
    stamp: "NOPE",
  },
  {
    dir: "u",
    title: "Swipe up to super like",
    text: "Really want it? It saves to your Matches.",
    key: "↑",
    label: "Super like",
    way: "up",
    lapTitle: "Press ↑ to super like",
    lapText: "Or drag it up. Really want it? It saves to your Matches.",
    color: "var(--second)",
    stamp: "SUPER LIKE",
  },
  {
    dir: "d",
    title: "Swipe down if you’ve seen it",
    text: "Tell us how it was. We won't show it again.",
    key: "↓",
    label: "Seen it",
    way: "down",
    lapTitle: "Press ↓ if you’ve seen it",
    lapText: "Or drag it down. Tell us how it was. We won't show it again.",
    color: "var(--seen)",
    stamp: "SEEN IT",
  },
] as const;
type Step = (typeof STEPS)[number];

const KEYS: Record<string, Dir> = { ArrowRight: "r", ArrowLeft: "l", ArrowUp: "u", ArrowDown: "d" };
const OUT: Record<Dir, [number, number]> = { r: [260, 20], l: [-260, 20], u: [0, -320], d: [0, 320] };
/** How far the small demo card has to go to count as a swipe. */
export const TUTORIAL_THRESHOLD = 60;
const FLY_MS = 320;

function stepOf(dir: Dir): Step {
  return STEPS.find((s) => s.dir === dir) ?? STEPS[0];
}

/** The ghost hand (a pointing finger with a touch ring) or, on laptops, a mouse cursor. */
function Ghost({ dir, laptop }: { dir: Dir; laptop: boolean }) {
  return (
    <span className={`tghost ${dir}${laptop ? " cursor" : ""}`} aria-hidden="true">
      {laptop ? (
        <svg viewBox="0 0 24 24" width="30" height="30">
          <path d="M5 2.5l13.5 10-6.2 1.1 3.6 6.6-2.6 1.4-3.6-6.6L5 19z" />
        </svg>
      ) : (
        <>
          <i className="ring" />
          <svg viewBox="0 0 24 24" width="48" height="48">
            <path d="M8 16.5V4.5a1.5 1.5 0 013 0V8.8a1.5 1.5 0 013 0v1.5a1.5 1.5 0 013 0v1.2a1.5 1.5 0 013 0V15a7 7 0 01-7 7h-1.6a6 6 0 01-4.3-1.8l-3.5-3.6a1.5 1.5 0 012.2-2.1z" />
          </svg>
        </>
      )}
    </span>
  );
}

export function Tutorial({ onDone }: { onDone: () => void }) {
  const reduce = useMedia(REDUCED_MOTION);
  const laptop = useMedia(LAPTOP);
  const [step, setStep] = useState(0);
  const [drag, setDrag] = useState<{ dx: number; dy: number } | null>(null);
  const [flying, setFlying] = useState<Dir | null>(null);
  const [miss, setMiss] = useState(false);
  const go = useRef<HTMLButtonElement>(null);
  const skip = useRef<HTMLButtonElement>(null);
  const start = useRef<{ x: number; y: number; id: number } | null>(null);
  const timer = useRef(0);
  const finished = step >= STEPS.length;
  const st = STEPS[Math.min(step, STEPS.length - 1)] ?? STEPS[0];

  /** The person swiped (or pressed) `dir`: the right way flies the card off and moves on, the wrong way says so. */
  const attempt = (dir: Dir) => {
    if (finished || flying) return;
    if (dir !== st.dir) {
      setMiss(true);
      setDrag(null);
      return;
    }
    setMiss(false);
    const next = () => {
      setFlying(null);
      setDrag(null);
      setStep((s) => s + 1);
    };
    if (reduce) {
      next(); // nothing flies: straight to the next step
      return;
    }
    setFlying(dir);
    timer.current = window.setTimeout(next, FLY_MS);
  };
  const attemptRef = useRef(attempt);
  useEffect(() => {
    attemptRef.current = attempt;
  });

  useEffect(() => () => window.clearTimeout(timer.current), []);

  useEffect(() => {
    go.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onDone();
      else if (e.key === "Tab") {
        // keep focus inside: Skip <-> Start swiping
        e.preventDefault();
        (document.activeElement === go.current ? skip : go).current?.focus();
      } else if (KEYS[e.key]) {
        e.preventDefault();
        attemptRef.current(KEYS[e.key] as Dir);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onDone]);

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (finished || flying || e.button !== 0) return;
    start.current = { x: e.clientX, y: e.clientY, id: e.pointerId };
    e.currentTarget.setPointerCapture?.(e.pointerId);
    setDrag({ dx: 0, dy: 0 });
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const s = start.current;
    if (!s || s.id !== e.pointerId) return;
    setDrag({ dx: e.clientX - s.x, dy: e.clientY - s.y });
  };
  const onPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    const s = start.current;
    if (!s || s.id !== e.pointerId) return;
    start.current = null;
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (Math.hypot(dx, dy) >= TUTORIAL_THRESHOLD) attempt(dirOf(dx, dy));
    else setDrag(null); // too short: spring back
  };
  const onPointerCancel = () => {
    start.current = null;
    setDrag(null);
  };

  // what the card shows: the direction it is being dragged / flying in
  const dist = drag ? Math.hypot(drag.dx, drag.dy) : 0;
  const moving: Dir | null = flying ?? (drag && dist > 12 ? dirOf(drag.dx, drag.dy) : null);
  const shown = moving ? stepOf(moving) : null;
  let transform: string | undefined;
  if (flying) {
    const [x, y] = OUT[flying];
    transform = `translate(${x}px, ${y}px) rotate(${x / 14}deg)`;
  } else if (drag) {
    transform = `translate(${drag.dx}px, ${drag.dy}px) rotate(${drag.dx / 14}deg)`;
  }
  const idle = !drag && !flying && !finished;

  const tryLine = miss
    ? laptop
      ? `Almost! Press ${st.key} or drag it ${st.way}.`
      : `Almost! Swipe it ${st.way}.`
    : laptop
      ? `Your turn: press ${st.key} or drag the card ${st.way}.`
      : `Your turn: swipe the card ${st.way}.`;

  return (
    <div className="tut" role="dialog" aria-modal="true" aria-label="How to swipe">
      <button ref={skip} type="button" className="tskip" onClick={onDone}>
        Skip
      </button>
      <div className="tstage" aria-hidden="true">
        {STEPS.map((s, i) => (
          <span
            key={s.dir}
            className={`tlab ${s.dir}${!finished && s.dir === st.dir ? " on" : ""}${i < step ? " done" : ""}${
              laptop && idle && !reduce && s.dir === st.dir ? " pulse" : ""
            }`}
            style={{ ["--tc2" as string]: s.color }}
          >
            {laptop ? (
              <>
                <kbd>{s.key}</kbd> {s.label}
              </>
            ) : s.dir === "u" ? (
              "↑ Super like"
            ) : s.dir === "l" ? (
              "← Pass"
            ) : s.dir === "r" ? (
              "Like →"
            ) : (
              "↓ Seen it"
            )}
            {i < step ? " ✓" : ""}
          </span>
        ))}
        {finished ? (
          <div className="tcard tdone">
            <b>✓</b>
            <i>You&apos;re ready</i>
          </div>
        ) : (
          <div
            key={step}
            className={`tcard${idle && !reduce ? ` demo ${st.dir}` : ""}${drag && !flying ? " held" : ""}${
              miss ? " miss" : ""
            }`}
            style={{ ["--tc" as string]: shown?.color ?? st.color, transform }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerCancel}
            data-testid="tutorial-card"
          >
            {shown ? (
              <span
                className="tst"
                style={{
                  ["--tc" as string]: shown.color,
                  opacity: flying ? 1 : Math.min(1, dist / TUTORIAL_THRESHOLD),
                }}
              >
                {shown.stamp}
              </span>
            ) : reduce ? (
              <span className="tarrow" style={{ color: st.color }}>
                {st.key}
              </span>
            ) : null}
            <i>Your next movie</i>
            {idle && !reduce ? <Ghost dir={st.dir} laptop={laptop} /> : null}
          </div>
        )}
      </div>
      <div className="tcap" aria-live="polite">
        {finished ? (
          <>
            <h2>You&apos;re all set!</h2>
            <p>Swipe through tonight&apos;s trailers. Your match shows up as you go.</p>
          </>
        ) : (
          <>
            <h2>{laptop ? st.lapTitle : st.title}</h2>
            <p>{laptop ? st.lapText : st.text}</p>
            <p className={`ttry${miss ? " miss" : ""}`}>{tryLine}</p>
          </>
        )}
      </div>
      <div className="tdots" aria-hidden="true">
        {STEPS.map((s, i) => (
          <i key={s.dir} className={i === step ? "on" : i < step ? "done" : ""} />
        ))}
      </div>
      <p style={{ margin: "2px 0 0", fontSize: 12, color: "var(--muted-text)" }}>
        {laptop
          ? "Click a card or press Enter to see its details."
          : "Tap a card any time to see its details."}
      </p>
      <button ref={go} type="button" className="cta" style={{ marginTop: "auto" }} onClick={onDone}>
        Start swiping
      </button>
    </div>
  );
}
