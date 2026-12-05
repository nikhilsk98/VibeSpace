/** The 12 Movie DNA dimensions in the model's order, with display labels. */
import type { Dimension, DnaScores } from "@/api/types";

export const DIMENSIONS: readonly Dimension[] = [
  "energy",
  "intensity",
  "pace",
  "humor",
  "darkness",
  "hopefulness",
  "emotional_intensity",
  "romance",
  "suspense",
  "complexity",
  "realism",
  "inspiration",
] as const;

export const DIMENSION_LABELS: Record<Dimension, string> = {
  energy: "Energy",
  intensity: "Intensity",
  pace: "Pace",
  humor: "Humor",
  darkness: "Darkness",
  hopefulness: "Hopefulness",
  emotional_intensity: "Emotion",
  romance: "Romance",
  suspense: "Suspense",
  complexity: "Complexity",
  realism: "Realism",
  inspiration: "Inspiration",
};

/** Score in [0, 1] as a whole percentage. */
export function percent(value: number): string {
  return `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%`;
}

/** The `n` strongest dimensions of a DNA vector, highest first. */
export function topDimensions(dna: DnaScores, n = 3): Dimension[] {
  return [...DIMENSIONS].sort((a, b) => dna[b] - dna[a]).slice(0, n);
}

/** A DNA map from the API (`{dimension: score}`) as a full vector; missing dimensions count as 0. */
export function toDna(map: Record<string, number>): DnaScores {
  return Object.fromEntries(DIMENSIONS.map((d) => [d, map[d] ?? 0])) as DnaScores;
}
