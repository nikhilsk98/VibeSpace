/**
 * The deck leads to the match (when the meter reaches 75%) and to the details (a tap). Both are lazy routes, and the
 * router keeps the deck on screen until a route's code has arrived: on a slow network the next card's trailer would
 * start before the match appeared. The deck loads both while the person is still deciding.
 */
export function preloadDeckRoutes(): Promise<unknown> {
  return Promise.all([import("@/pages/Match"), import("@/pages/Details")]).catch(() => undefined);
}

/** Run ``task`` once the browser is idle (at most 2 s), so loading never competes with the first paint and taps. */
export function whenIdle(task: () => void): () => void {
  if (typeof window.requestIdleCallback !== "function") {
    const t = window.setTimeout(task, 0);
    return () => window.clearTimeout(t);
  }
  const id = window.requestIdleCallback(task, { timeout: 2000 });
  return () => window.cancelIdleCallback(id);
}
