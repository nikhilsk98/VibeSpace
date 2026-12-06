/** First-time swipe tutorial: a demo card swipes each way with a caption. Shown once (Skip / Start swiping).
 *  On laptops the captions lead with the arrow keys (and dragging with the mouse) instead of touch swipes. */
import { useEffect, useRef, useState } from "react";
import { LAPTOP, REDUCED_MOTION, useMedia } from "@/hooks/useMedia";

const STEPS = [
  {
    dir: "r",
    title: "Swipe right to like",
    text: "We'll show you more movies like it.",
    key: "→",
    label: "Like",
    lapTitle: "Press → to like",
    lapText: "Or drag the card right. We'll show you more movies like it.",
    move: "translate(26px,0) rotate(10deg)",
    color: "var(--main)",
    stamp: "LIKE",
  },
  {
    dir: "l",
    title: "Swipe left to pass",
    text: "Not your vibe? It goes away.",
    key: "←",
    label: "Pass",
    lapTitle: "Press ← to pass",
    lapText: "Or drag it left. Not your vibe? It goes away.",
    move: "translate(-26px,0) rotate(-10deg)",
    color: "var(--pass)",
    stamp: "NOPE",
  },
  {
    dir: "u",
    title: "Swipe up to super like",
    text: "Really want it? It saves to your Matches.",
    key: "↑",
    label: "Super like",
    lapTitle: "Press ↑ to super like",
    lapText: "Or drag it up. Really want it? It saves to your Matches.",
    move: "translate(0,-14px)",
    color: "var(--second)",
    stamp: "SUPER LIKE",
  },
  {
    dir: "d",
    title: "Swipe down if you’ve seen it",
    text: "Tell us how it was. We won't show it again.",
    key: "↓",
    label: "Seen it",
    lapTitle: "Press ↓ if you’ve seen it",
    lapText: "Or drag it down. Tell us how it was. We won't show it again.",
    move: "translate(0,14px)",
    color: "var(--seen)",
    stamp: "SEEN IT",
  },
] as const;
const STEP_MS = 2000;

export function Tutorial({ onDone }: { onDone: () => void }) {
  const reduce = useMedia(REDUCED_MOTION);
  const laptop = useMedia(LAPTOP);
  const [step, setStep] = useState(0);
  const [moving, setMoving] = useState(!reduce);
  const go = useRef<HTMLButtonElement>(null);
  const skip = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    go.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onDone();
      else if (e.key === "Tab") {
        // keep focus inside: Skip <-> Start swiping
        e.preventDefault();
        (document.activeElement === go.current ? skip : go).current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onDone]);

  useEffect(() => {
    if (reduce) return;
    const back = window.setTimeout(() => setMoving(false), 1100);
    const next = window.setTimeout(() => {
      setStep((s) => (s + 1) % STEPS.length);
      setMoving(true);
    }, STEP_MS);
    return () => {
      window.clearTimeout(back);
      window.clearTimeout(next);
    };
  }, [step, reduce]);

  const st = STEPS[step] ?? STEPS[0];
  return (
    <div className="tut" role="dialog" aria-modal="true" aria-label="How to swipe">
      <button ref={skip} type="button" className="tskip" onClick={onDone}>
        Skip
      </button>
      <div className="tstage" aria-hidden="true">
        {STEPS.map((s) => (
          <span
            key={s.dir}
            className={`tlab ${s.dir}${s.dir === st.dir ? " on" : ""}`}
            style={{ ["--tc2" as string]: st.color }}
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
          </span>
        ))}
        <div
          className={`tcard${moving || reduce ? " go" : ""}`}
          style={{ ["--tc" as string]: st.color, transform: moving && !reduce ? st.move : undefined }}
        >
          <span className="tst">{st.stamp}</span>
          <i>Your next movie</i>
        </div>
      </div>
      <div className="tcap" aria-live="polite">
        <h2>{laptop ? st.lapTitle : st.title}</h2>
        <p>{laptop ? st.lapText : st.text}</p>
      </div>
      <div className="tdots" aria-hidden="true">
        {STEPS.map((s, i) => (
          <i key={s.dir} className={i === step ? "on" : ""} />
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
