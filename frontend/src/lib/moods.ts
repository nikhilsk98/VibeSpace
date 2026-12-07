import type { FeelingId, MoodId } from "@/api/types";

/** The 8 moods (design order) and the 6 "right now" feelings, with their labels. */
export const MOODS: readonly { id: MoodId; label: string }[] = [
  { id: "hyped", label: "Hyped" },
  { id: "cozy", label: "Cozy" },
  { id: "inspired", label: "Inspired" },
  { id: "scared", label: "Scared" },
  { id: "laughing", label: "Laughing" },
  { id: "mind_blown", label: "Mind-blown" },
  { id: "in_love", label: "In love" },
  { id: "thoughtful", label: "Thoughtful" },
];

export const FEELINGS: readonly { id: FeelingId; label: string }[] = [
  { id: "drained", label: "Drained" },
  { id: "stressed", label: "Stressed" },
  { id: "bored", label: "Bored" },
  { id: "restless", label: "Restless" },
  { id: "heartbroken", label: "Heartbroken" },
  { id: "fine_actually", label: "Fine, actually" },
];

export const MAX_MOODS = 3;

export function moodLabel(id: string): string {
  return MOODS.find((m) => m.id === id)?.label ?? id;
}

export function feelingLabel(id: string): string {
  return FEELINGS.find((f) => f.id === id)?.label ?? id;
}

/** "Hyped + Inspired" */
export function moodsText(ids: readonly string[]): string {
  return ids.map(moodLabel).join(" + ");
}

/** Toggle a mood. With 3 picked a 4th is not added (one has to be removed first): nothing is dropped silently. */
export function toggleMood(current: readonly MoodId[], id: MoodId): MoodId[] {
  if (current.includes(id)) return current.filter((m) => m !== id);
  if (current.length >= MAX_MOODS) return [...current];
  return [...current, id];
}
