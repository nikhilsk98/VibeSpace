// Recommendation logic of the mock API, following the Phase 4 recommendation flow: target DNA (+ current-mood
// limits) blended with the session vector, hard filters, score = 1 - weighted distance, MMR (lambda 0.7), and
// the session update rules (like +0.3, love +0.5, skip -0.15 towards/away from the movie, clipped to [0, 1]).
import { DIMENSIONS } from "./catalog.mjs";

const clip = (v) => Math.min(1, Math.max(0, v));
export const STEP = { like: 0.3, love: 0.5, skip: -0.15 };

export function weightedDistance(a, b, w) {
  let s = 0;
  for (const d of DIMENSIONS) s += (w[d] ?? 1 / 12) * Math.abs(a[d] - b[d]);
  return s;
}

export function updateVector(s, m, action) {
  const k = STEP[action];
  return Object.fromEntries(DIMENSIONS.map((d) => [d, clip(s[d] + k * (m[d] - s[d]))]));
}

export function meanVector(vectors) {
  if (vectors.length === 0) return null;
  return Object.fromEntries(
    DIMENSIONS.map((d) => [d, vectors.reduce((t, v) => t + v[d], 0) / vectors.length]),
  );
}

function applyLimits(target, limits) {
  const t = { ...target };
  for (const [d, lim] of Object.entries(limits ?? {})) {
    if (lim.max !== undefined) t[d] = Math.min(t[d], lim.max);
    if (lim.min !== undefined) t[d] = Math.max(t[d], lim.min);
  }
  return t;
}

function passes(movie, filters) {
  if (filters?.languages?.length && !filters.languages.includes(movie.language)) return false;
  if (filters?.max_runtime && movie.runtime > filters.max_runtime) return false;
  if (filters?.exclude_genres?.length && movie.genres.some((g) => filters.exclude_genres.includes(g)))
    return false;
  return true;
}

export function why(movie, target, weights) {
  return [...DIMENSIONS]
    .sort(
      (a, b) =>
        (weights[b] ?? 0) * (1 - Math.abs(movie.dna[b] - target[b])) -
        (weights[a] ?? 0) * (1 - Math.abs(movie.dna[a] - target[a])),
    )
    .slice(0, 3)
    .map((d) => ({
      dimension: d,
      movie_score: Number(movie.dna[d].toFixed(4)),
      target: Number(target[d].toFixed(4)),
      text: `${d.replace("_", " ")} ${movie.dna[d].toFixed(2)} (mood wants ${target[d].toFixed(2)})`,
    }));
}

/** A card as API v2 returns it (contract C4 `Card`): no DNA vector, scores and the "why" lines. */
export function toCard(movie, target, weights) {
  const match = Number((1 - weightedDistance(movie.dna, target, weights)).toFixed(4));
  const { dna: _dna, ...rest } = movie;
  return {
    ...rest,
    match_score: match,
    rank_score: match,
    dna_source: "label",
    sources: ["dna_knn"],
    why: why(movie, target, weights),
  };
}

/** Top-k cards for `target` among movies not in `seen`, with MMR diversity. */
export function recommend({ catalog, target, weights, filters, seen, k = 10, lambda = 0.7 }) {
  const pool = catalog
    .filter((m) => !seen.has(m.movie_id) && passes(m, filters))
    .map((m) => ({ m, score: 1 - weightedDistance(m.dna, target, weights) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 60);
  const picked = [];
  while (picked.length < k && pool.length) {
    let best = 0;
    let bestValue = -Infinity;
    pool.forEach((c, i) => {
      const sim = picked.length
        ? Math.max(...picked.map((p) => 1 - weightedDistance(p.m.dna, c.m.dna, weights)))
        : 0;
      const value = lambda * c.score - (1 - lambda) * sim;
      if (value > bestValue) {
        bestValue = value;
        best = i;
      }
    });
    picked.push(pool.splice(best, 1)[0]);
  }
  return picked.map((p) => toCard(p.m, target, weights));
}

export function moodTarget(moods, moodId, currentId) {
  const mood = moods.moods.find((m) => m.id === moodId);
  if (!mood) return null;
  const current = moods.current_moods.find((c) => c.id === currentId);
  return { target: applyLimits(mood.target, current?.limits), weights: mood.weights };
}

/** Fairness score: mean member match - 0.5 * max(0, 0.5 - min member match) (array or object of matches). */
export function fairness(matches) {
  const values = Object.values(matches);
  if (!values.length) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return mean - 0.5 * Math.max(0, 0.5 - Math.min(...values));
}
