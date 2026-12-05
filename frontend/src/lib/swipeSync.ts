/**
 * Signed-in swipes go to /api/swipes in small batches. The newest swipe is held back until the next one (or until
 * the page is hidden) so that undo can still take it back without a server call.
 */
import type { MoodId, FeelingId } from "@/api/types";
import { getApi } from "@/services";

type Live = { movie_id: number; action: "like" | "superlike" | "pass" };

let pending: Live[] = [];
let context: { moods: MoodId[]; feeling: FeelingId | null } = { moods: ["cozy"], feeling: null };
let inflight: Promise<void> = Promise.resolve();

export function queueSwipe(item: Live, moods: MoodId[], feeling: FeelingId | null): void {
  pending = [...pending.filter((p) => p.movie_id !== item.movie_id), item];
  context = { moods: moods.length ? moods : ["cozy"], feeling };
  void flush(1);
}

/** Undo: drop the held-back swipe for this movie. Returns false if it had already been sent. */
export function unqueueSwipe(movieId: number): boolean {
  const before = pending.length;
  pending = pending.filter((p) => p.movie_id !== movieId);
  return pending.length < before;
}

/** Send everything except the newest `hold` swipes. */
export function flush(hold = 0): Promise<void> {
  const ready = pending.slice(0, Math.max(0, pending.length - hold));
  if (!ready.length) return inflight;
  pending = pending.slice(ready.length);
  const body = {
    swipes: ready,
    guest_sync: false,
    moods: context.moods,
    ...(context.feeling ? { feeling: context.feeling } : {}),
  };
  inflight = inflight
    .then(() => getApi().swipes(body))
    .then(() => undefined)
    .catch(() => {
      // keep them for the next flush
      pending = [...ready.filter((r) => !pending.some((p) => p.movie_id === r.movie_id)), ...pending];
    });
  return inflight;
}

export function pendingSwipes(): readonly Live[] {
  return pending;
}

/** Test helper. */
export function resetSwipeSync(): void {
  pending = [];
  inflight = Promise.resolve();
}

if (typeof document !== "undefined") {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") void flush(0);
  });
}
