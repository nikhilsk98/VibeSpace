/** Swipe directions and their actions (shared by the deck, the tutorial and the tests). */
import type { Card } from "@/api/types";
import type { Action } from "@/store/session";

export type Dir = "r" | "l" | "u" | "d";
export const ACTION_OF: Record<Dir, Action> = { r: "like", l: "pass", u: "superlike", d: "seen" };
/** Drag distance (px) that counts as a swipe. */
export const THRESHOLD = 100;

export function dirOf(dx: number, dy: number): Dir {
  return Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? "r" : "l") : dy < 0 ? "u" : "d";
}

/** "Sylvester Stallone, Talia Shire +2" */
export function castLine(card: Pick<Card, "cast">): string {
  const names = card.cast.map((c) => c.name);
  if (names.length <= 2) return names.join(", ");
  return `${names.slice(0, 2).join(", ")} +${names.length - 2}`;
}
