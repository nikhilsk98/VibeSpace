/**
 * The card stack. Drag the top card (or use the buttons / arrow keys): right like, left pass, up super like,
 * down seen it. While dragging, the card edge and the matching stamp light up. A tap (or Enter) opens the details.
 */
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import type { Card } from "@/api/types";
import { Icon, type IconName } from "@/components/Icons";
import { MovieCardBody } from "@/components/MovieCard";
import { REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { ACTION_OF, dirOf, THRESHOLD, type Dir } from "@/lib/swipe";
import type { Action } from "@/store/session";

const EDGE: Record<Dir, string> = {
  r: "var(--main)",
  l: "var(--pass)",
  u: "var(--second)",
  d: "var(--seen)",
};
const OUT: Record<Dir, [number, number]> = { r: [480, 30], l: [-480, 30], u: [0, -720], d: [0, 720] };
const KEYS: Record<string, Dir> = { ArrowRight: "r", ArrowLeft: "l", ArrowUp: "u", ArrowDown: "d" };
const PAST: Record<Action, string> = {
  like: "Liked",
  pass: "Passed",
  superlike: "Super liked",
  seen: "Seen",
};
const TAP = 8;

function paint(el: HTMLElement, dx: number, dy: number) {
  const dir = dirOf(dx, dy);
  const dist = Math.hypot(dx, dy);
  el.style.transform = `translate(${dx}px, ${dy}px) rotate(${dx / 14}deg)`;
  el.querySelectorAll<HTMLElement>(".stamp").forEach((s) => (s.style.opacity = "0"));
  if (dist > 12) {
    const stamp = el.querySelector<HTMLElement>(`.stamp.${dir}`);
    if (stamp) stamp.style.opacity = String(Math.min(1, dist / THRESHOLD));
    el.style.setProperty("--edge", EDGE[dir]);
  } else {
    el.style.setProperty("--edge", "var(--line)");
  }
}

function typing(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  return !!el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName));
}

export function Deck({
  cards,
  onSwipe,
  onOpen,
  onUndo,
  canUndo,
  media,
  height,
  keyboard = true,
  empty,
  className,
}: {
  cards: Card[];
  onSwipe: (card: Card, action: Action) => void;
  onOpen: (card: Card) => void;
  onUndo: () => void;
  canUndo: boolean;
  media?: (card: Card) => ReactNode;
  height?: number;
  keyboard?: boolean;
  empty?: ReactNode;
  /** extra class on the deck (the watch party hides the details hint with it) */
  className?: string;
}) {
  const reduce = useMedia(REDUCED_MOTION);
  const topRef = useRef<HTMLElement>(null);
  const busy = useRef(false);
  const [said, setSaid] = useState("");
  const top = cards[0];
  const next = cards[1];

  useEffect(() => {
    busy.current = false;
  }, [top?.id]);

  const fly = useCallback(
    (dir: Dir) => {
      const el = topRef.current;
      if (!top || !el || busy.current) return;
      busy.current = true;
      const [x, y] = OUT[dir];
      paint(el, x / 5, y / 5);
      const done = () => {
        setSaid(`${PAST[ACTION_OF[dir]]} ${top.title}`);
        onSwipe(top, ACTION_OF[dir]);
      };
      if (reduce) {
        done();
        return;
      }
      requestAnimationFrame(() => {
        el.style.transition = "transform .35s ease-in";
        el.style.transform = `translate(${x}px, ${y}px) rotate(${x / 14}deg)`;
      });
      window.setTimeout(done, 320);
    },
    [top, onSwipe, reduce],
  );

  useEffect(() => {
    if (!keyboard) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || typing(e.target)) return;
      if (document.querySelector('[aria-modal="true"]')) return;
      const dir = KEYS[e.key];
      if (dir) {
        e.preventDefault();
        fly(dir);
      } else if (e.key === "Enter" && top) {
        const t = e.target as HTMLElement | null;
        if (t && t !== document.body && !t.classList.contains("deck")) return;
        e.preventDefault();
        onOpen(top);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [keyboard, fly, onOpen, top]);

  // pointer drag on the top card
  const drag = useRef<{ x: number; y: number; id: number } | null>(null);
  const onPointerDown = (e: React.PointerEvent<HTMLElement>) => {
    if (busy.current || e.button !== 0) return;
    if ((e.target as Element).closest("button, a, [data-nodrag]")) return;
    drag.current = { x: e.clientX, y: e.clientY, id: e.pointerId };
    e.currentTarget.setPointerCapture?.(e.pointerId);
    e.currentTarget.style.transition = "none";
  };
  const onPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    paint(e.currentTarget, e.clientX - d.x, e.clientY - d.y);
  };
  const onPointerUp = (e: React.PointerEvent<HTMLElement>) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    drag.current = null;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    const el = e.currentTarget;
    if (Math.hypot(dx, dy) > THRESHOLD) {
      fly(dirOf(dx, dy));
    } else {
      el.style.transition = reduce ? "none" : "transform .25s";
      paint(el, 0, 0);
      el.style.transform = "";
      if (Math.hypot(dx, dy) < TAP && top) onOpen(top);
    }
  };
  const onPointerCancel = (e: React.PointerEvent<HTMLElement>) => {
    drag.current = null;
    paint(e.currentTarget, 0, 0);
    e.currentTarget.style.transform = "";
  };

  const acts: {
    dir: Dir | "undo";
    cls: string;
    color: string;
    icon: IconName;
    label: string;
    tip: string;
  }[] = [
    { dir: "undo", cls: "s", color: "var(--muted)", icon: "undo", label: "Undo", tip: "Undo" },
    { dir: "l", cls: "l", color: "var(--pass)", icon: "x", label: "Pass", tip: "Pass (←)" },
    { dir: "u", cls: "m", color: "var(--second)", icon: "star", label: "Super like", tip: "Super like (↑)" },
    { dir: "r", cls: "l", color: "var(--main)", icon: "heart", label: "Like", tip: "Like (→)" },
    { dir: "d", cls: "s", color: "var(--seen)", icon: "eye", label: "Seen it", tip: "Seen it (↓)" },
  ];

  return (
    <>
      <div
        className={className ? `deck ${className}` : "deck"}
        role="group"
        aria-roledescription="card deck"
        aria-label="Movie deck. Arrow keys: right like, left pass, up super like, down seen it. Enter opens the details."
        style={height ? { flex: "none", height } : undefined}
        data-testid="deck"
      >
        {next ? (
          <article key={next.id} className="mcard behind" aria-hidden="true">
            <MovieCardBody card={next} />
          </article>
        ) : null}
        {top ? (
          <article
            key={top.id}
            ref={topRef}
            className="mcard top"
            aria-label={`${top.title}, ${top.match_percent}% match`}
            data-testid="top-card"
            data-movie-id={top.id}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerCancel}
          >
            <MovieCardBody card={top} media={media?.(top)} onOpen={() => onOpen(top)} />
          </article>
        ) : (
          empty
        )}
      </div>
      <div className="acts">
        {acts.map((a) => (
          <button
            key={a.label}
            type="button"
            className={`act ${a.cls}`}
            style={{ color: a.color }}
            aria-label={a.label}
            data-tip={a.tip}
            disabled={a.dir === "undo" ? !canUndo : !top}
            onClick={() => (a.dir === "undo" ? onUndo() : fly(a.dir))}
          >
            <Icon name={a.icon} />
          </button>
        ))}
      </div>
      <p className="sr-only" aria-live="polite">
        {said}
      </p>
    </>
  );
}
