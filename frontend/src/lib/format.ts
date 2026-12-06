import type { ApiHealth, Card, Provider } from "@/api/types";

/** 118 -> "1h 58m", 120 -> "2h", 45 -> "45m". */
export function runtimeText(minutes: number | null | undefined): string | null {
  if (!minutes || minutes <= 0) return null;
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  if (!h) return `${m}m`;
  return m ? `${h}h ${m}m` : `${h}h`;
}

/** "Sylvester Stallone" -> "SS". */
export function initials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  const first = parts[0]?.[0] ?? "";
  const last = parts.length > 1 ? (parts[parts.length - 1]?.[0] ?? "") : "";
  return (first + last).toUpperCase() || "?";
}

/** The card's provider chips: streaming first (user's own ticked), then one dimmed rental line. */
export function providerChips(
  card: Pick<Card, "providers">,
  limit = 4,
): { label: string; kind: "mine" | "other" | "rent" }[] {
  const stream = [...card.providers.stream].sort(
    (a, b) => Number(b.is_user_service) - Number(a.is_user_service),
  );
  const chips: { label: string; kind: "mine" | "other" | "rent" }[] = stream
    .slice(0, limit)
    .map((p) => ({ label: p.name, kind: p.is_user_service ? "mine" : "other" }));
  const rent = card.providers.rent[0] ?? card.providers.buy[0];
  if (chips.length < limit && rent) {
    const verb = card.providers.rent.length ? "Rent" : "Buy";
    chips.push({ label: `${verb}: ${rent.name}`, kind: "rent" });
  }
  return chips;
}

/** "Prime Video ✓" for the user's services, plain names otherwise. */
export function providerName(p: Provider): string {
  return p.is_user_service ? `${p.name} ✓` : p.name;
}

/** "2016 · Prime Video ✓" | "1993 · Rent only" (more-like-this and lists). */
export function yearAvailability(card: Pick<Card, "year" | "availability_summary">): string {
  const parts = [card.year ? String(card.year) : "", card.availability_summary];
  return parts
    .filter(Boolean)
    .map((p, i) => (i ? p.charAt(0).toUpperCase() + p.slice(1) : p))
    .join(" · ");
}

/** "0:12 / 0:30". */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** "Dec 2" from an ISO date (local time). */
export function shortDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

/** "/movie/123-rocky-1976" */
export function moviePath(card: Pick<Card, "id" | "slug">): string {
  return `/movie/${card.id}-${card.slug}`;
}

/** The movie id at the start of a `:idSlug` route parameter ("123-rocky-1976" -> 123). */
export function movieIdOf(param: string | undefined): number | null {
  const m = /^(\d+)/.exec(param ?? "");
  return m ? Number(m[1]) : null;
}

const GENRE_WORDS: Record<string, string> = { tv: "TV", "sci-fi": "Sci-Fi", "film-noir": "Film-Noir" };

/** "science fiction" → "Science Fiction", "tv movie" → "TV Movie" (the catalog stores genres lowercase). */
export function genreLabel(genre: string): string {
  return genre
    .trim()
    .split(/\s+/)
    .map((w) => GENRE_WORDS[w.toLowerCase()] ?? w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

const MODEL_LABELS = [
  ["movie_dna", "Movie DNA"],
  ["two_tower", "two-tower"],
  ["ranker", "ranker"],
  ["catalog_dna", "catalog DNA"],
  ["signals", "signals"],
] as const;

/**
 * The "About" line in "How VibeSpace works": the model versions from `/api/health` (`model_versions` on newer APIs;
 * older ones report the mood mapping, the ranker and the details version instead). Null when nothing is known.
 */
export function aboutLine(health: ApiHealth | null | undefined): string | null {
  if (!health) return null;
  const versions = health.model_versions;
  const parts: string[] = [];
  if (versions) {
    for (const [key, label] of MODEL_LABELS) {
      const v = versions[key];
      if (v) parts.push(`${label} ${v}`);
    }
  }
  if (!parts.length) {
    if (health.mood_mapping) parts.push(`Movie DNA mapping ${health.mood_mapping}`);
    if (health.ranker) parts.push(`ranker ${health.ranker}`);
    if (health.details_version) parts.push(`catalog ${health.details_version}`);
  }
  return parts.length ? parts.join(" · ") : null;
}
