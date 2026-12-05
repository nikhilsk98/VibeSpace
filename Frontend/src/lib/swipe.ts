/** Map drags and keys to swipe actions (right = like, left = skip, up = love). */
import type { SwipeAction } from "@/api/types";

const THRESHOLD = 110;

export function actionFromDrag(offset: { x: number; y: number }): SwipeAction | null {
  if (offset.y < -THRESHOLD && Math.abs(offset.y) > Math.abs(offset.x)) return "love";
  if (offset.x > THRESHOLD) return "like";
  if (offset.x < -THRESHOLD) return "skip";
  return null;
}

export function actionFromKey(key: string): SwipeAction | null {
  if (key === "ArrowRight") return "like";
  if (key === "ArrowLeft") return "skip";
  if (key === "ArrowUp") return "love";
  return null;
}
