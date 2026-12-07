/**
 * Movies the browser never suggests again, whatever the API sends: the deck skips everything already swiped or
 * marked seen tonight, and tonight's match and its runners-up skip movies marked seen or passed.
 */
import type { MatchResponse } from "@/api/types";
import type { SessionData, TonightMatch } from "@/store/session";

type Tonight = Pick<SessionData, "swipes" | "seen">;

/** Ids the deck must not show: every swipe tonight (like, super like, pass, seen) and every seen answer. */
export function deckExcluded(data: Tonight): Set<number> {
  return new Set([...data.swipes.map((s) => s.id), ...data.seen.map((s) => s.id)]);
}

/** Ids a match or runner-up must not be: seen (rated or not) or passed. Liked movies stay candidates. */
export function matchExcluded(data: Tonight): Set<number> {
  return new Set([
    ...data.seen.map((s) => s.id),
    ...data.swipes.filter((s) => s.action === "pass" || s.action === "seen").map((s) => s.id),
  ]);
}

/** The match without excluded runners-up; null when the match itself is excluded (ask the API again). */
export function cleanMatch(result: MatchResponse, excluded: ReadonlySet<number>): MatchResponse | null {
  if (excluded.has(result.movie.id)) return null;
  const runners = result.runners_up.filter((c) => !excluded.has(c.id));
  return runners.length === result.runners_up.length ? result : { ...result, runners_up: runners };
}

/** Tonight's stored match, cleaned the same way. */
export function cleanTonight(match: TonightMatch | null, excluded: ReadonlySet<number>): TonightMatch | null {
  if (!match) return null;
  const result = cleanMatch(match.result, excluded);
  if (!result) return null;
  return result === match.result ? match : { ...match, result };
}
