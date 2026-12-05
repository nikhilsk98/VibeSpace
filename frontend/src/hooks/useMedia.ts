import { useSyncExternalStore } from "react";

/** True while the media query matches (re-renders on change). */
export function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (notify) => {
      const mql = window.matchMedia(query);
      mql.addEventListener("change", notify);
      return () => mql.removeEventListener("change", notify);
    },
    () => window.matchMedia(query).matches,
    () => false,
  );
}

export const LAPTOP = "(min-width: 900px)";
export const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";
