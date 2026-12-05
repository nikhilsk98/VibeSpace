// Synthetic movie catalog for the mock API (no real data is committed): titles, genres and DNA vectors are
// generated from a fixed seed so every run, test and screenshot is reproducible.
export const DIMENSIONS = [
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
];

// Genre archetypes: DNA centres a movie of that genre is drawn around.
const ARCHETYPES = {
  action: [0.9, 0.85, 0.9, 0.4, 0.5, 0.55, 0.5, 0.3, 0.8, 0.45, 0.4, 0.6],
  comedy: [0.6, 0.3, 0.6, 0.95, 0.2, 0.8, 0.45, 0.5, 0.25, 0.3, 0.5, 0.5],
  drama: [0.35, 0.6, 0.35, 0.3, 0.55, 0.55, 0.9, 0.5, 0.45, 0.65, 0.8, 0.7],
  horror: [0.6, 0.9, 0.55, 0.2, 0.95, 0.15, 0.6, 0.15, 0.95, 0.45, 0.3, 0.2],
  romance: [0.4, 0.4, 0.4, 0.55, 0.2, 0.85, 0.8, 0.95, 0.3, 0.35, 0.6, 0.6],
  science_fiction: [0.75, 0.7, 0.7, 0.35, 0.55, 0.55, 0.55, 0.3, 0.75, 0.9, 0.25, 0.7],
  family: [0.65, 0.25, 0.6, 0.8, 0.1, 0.95, 0.6, 0.35, 0.3, 0.3, 0.3, 0.85],
  documentary: [0.3, 0.45, 0.3, 0.3, 0.45, 0.6, 0.6, 0.15, 0.25, 0.6, 0.97, 0.85],
  thriller: [0.7, 0.85, 0.75, 0.2, 0.8, 0.3, 0.6, 0.25, 0.95, 0.75, 0.55, 0.35],
  crime: [0.6, 0.85, 0.6, 0.35, 0.9, 0.25, 0.65, 0.2, 0.85, 0.75, 0.7, 0.3],
};
const GENRES = Object.keys(ARCHETYPES);
const A = [
  "Midnight",
  "Silver",
  "Neon",
  "Paper",
  "Hidden",
  "Golden",
  "Broken",
  "Velvet",
  "Electric",
  "Quiet",
  "Wild",
  "Last",
  "Crimson",
  "Glass",
  "Northern",
  "Lucky",
];
const B = [
  "Harbor",
  "Signal",
  "Orchard",
  "Run",
  "Kingdom",
  "Letters",
  "Engine",
  "Lanterns",
  "Frontier",
  "Promise",
  "Static",
  "Garden",
  "Tide",
  "Circuit",
  "Summer",
  "Echo",
];
const LANGS = ["en", "en", "en", "en", "fr", "es", "hi", "ja", "ko"];

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clip = (v) => Math.min(1, Math.max(0, v));

export function buildCatalog(n = 240, seed = 42) {
  const r = rng(seed);
  const movies = [];
  for (let i = 0; i < n; i++) {
    const g1 = GENRES[Math.floor(r() * GENRES.length)];
    let g2 = GENRES[Math.floor(r() * GENRES.length)];
    if (g2 === g1) g2 = null;
    const base = ARCHETYPES[g1].map((v, k) => (g2 ? 0.7 * v + 0.3 * ARCHETYPES[g2][k] : v));
    const dna = Object.fromEntries(
      DIMENSIONS.map((d, k) => [d, Number(clip(base[k] + (r() - 0.5) * 0.35).toFixed(4))]),
    );
    movies.push({
      movie_id: 1000 + i,
      title: `${A[Math.floor(r() * A.length)]} ${B[Math.floor(r() * B.length)]}${i % 7 === 0 ? ` ${2 + (i % 3)}` : ""}`,
      year: 1975 + Math.floor(r() * 50),
      genres: g2 ? [g1, g2] : [g1],
      runtime: 80 + Math.floor(r() * 80),
      language: LANGS[Math.floor(r() * LANGS.length)],
      poster_url: null,
      trailer_url: i % 3 === 0 ? `https://www.youtube.com/watch?v=mock${i}` : null,
      dna,
    });
  }
  return movies;
}
