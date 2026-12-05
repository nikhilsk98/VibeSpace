/**
 * The swipe deck: drag the top card (right = like, left = skip, up = love), use the buttons, or the keyboard
 * (→ like, ← skip, ↑ love). Swipes are optimistic: the next card shows at once and the server's next cards
 * replace the rest of the queue when they arrive.
 */
import { AnimatePresence, motion, useIsPresent, useReducedMotion, type PanInfo } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import type { Card, SwipeAction } from "@/api/types";
import { actionFromDrag, actionFromKey } from "@/lib/swipe";
import { MovieCard } from "./MovieCard";
import { EmptyState } from "./States";

const EXIT: Record<SwipeAction, { x: number; y: number }> = {
  like: { x: 600, y: 0 },
  skip: { x: -600, y: 0 },
  love: { x: 0, y: -700 },
};

/** The current card; while it animates out it is hidden from assistive tech and loses its test id. */
function TopCard({ card }: { card: Card }) {
  const present = useIsPresent();
  return (
    <div
      className="h-full"
      aria-hidden={present ? undefined : true}
      data-testid={present ? "top-card" : "leaving-card"}
      data-movie-id={card.movie_id}
    >
      <MovieCard card={card} priority />
    </div>
  );
}

interface Props {
  cards: Card[];
  onSwipe(action: SwipeAction): void;
  busy?: boolean;
  emptyMessage?: string;
}

export function SwipeDeck({
  cards,
  onSwipe,
  busy = false,
  emptyMessage = "You've seen every card for this mood.",
}: Props) {
  const reduce = useReducedMotion();
  const [exit, setExit] = useState<SwipeAction>("skip");
  const [announce, setAnnounce] = useState("");
  const top = cards[0];

  const swipe = useCallback(
    (action: SwipeAction) => {
      if (!top) return;
      setExit(action);
      setAnnounce(`${action === "skip" ? "Skipped" : action === "love" ? "Loved" : "Liked"} ${top.title}`);
      onSwipe(action);
    },
    [top, onSwipe],
  );

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) return;
      const action = actionFromKey(e.key);
      if (action) {
        e.preventDefault();
        swipe(action);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [swipe]);

  return (
    <section
      aria-label="Swipe deck"
      className="mx-auto w-full max-w-sm"
      data-queue={cards.map((c) => c.movie_id).join(",")}
    >
      <p className="sr-only" aria-live="polite">
        {announce}
      </p>
      <div className="relative h-[min(78vh,640px)]">
        {!top && <EmptyState title="No more cards">{emptyMessage}</EmptyState>}
        <AnimatePresence initial={false} custom={exit}>
          {top && (
            <motion.div
              key={top.movie_id}
              className="absolute inset-0 cursor-grab touch-none active:cursor-grabbing"
              drag={reduce ? false : true}
              dragSnapToOrigin
              dragElastic={0.6}
              onDragEnd={(_e: unknown, info: PanInfo) => {
                const action = actionFromDrag(info.offset);
                if (action) swipe(action);
              }}
              initial={reduce ? { opacity: 0 } : { scale: 0.96, opacity: 0 }}
              animate={{ scale: 1, opacity: 1, x: 0, y: 0, rotate: 0 }}
              exit={
                reduce
                  ? { opacity: 0 }
                  : { ...EXIT[exit], opacity: 0, rotate: exit === "like" ? 12 : exit === "skip" ? -12 : 0 }
              }
              transition={{ duration: reduce ? 0 : 0.25 }}
            >
              <TopCard card={top} />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      <div className="mt-4 grid grid-cols-3 gap-3" role="group" aria-label="Swipe actions">
        <button
          type="button"
          className="btn-secondary"
          onClick={() => swipe("skip")}
          disabled={!top}
          aria-keyshortcuts="ArrowLeft"
        >
          <span aria-hidden="true">✕</span> Skip
        </button>
        <button
          type="button"
          className="btn-primary bg-rose-600 hover:bg-rose-700"
          onClick={() => swipe("love")}
          disabled={!top}
          aria-keyshortcuts="ArrowUp"
        >
          <span aria-hidden="true">♥</span> Love
        </button>
        <button
          type="button"
          className="btn-primary"
          onClick={() => swipe("like")}
          disabled={!top}
          aria-keyshortcuts="ArrowRight"
        >
          <span aria-hidden="true">✓</span> Like
        </button>
      </div>
      <p className="mt-2 text-center text-xs text-slate-500 dark:text-slate-400">
        Drag the card or use ← skip · ↑ love · → like{busy ? " · updating…" : ""}
      </p>
    </section>
  );
}
