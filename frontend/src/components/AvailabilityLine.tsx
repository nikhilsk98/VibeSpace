/** "On Prime Video ✓ and Max" with the person's own services in Cobalt. */
import type { MatchResponse } from "@/api/types";

export function AvailabilityLine({ result }: { result: Pick<MatchResponse, "availability_text" | "movie"> }) {
  const mine = result.movie.providers.stream.filter((p) => p.is_user_service).map((p) => `${p.name} ✓`);
  if (!mine.length) return <>{result.availability_text}</>;
  const pattern = new RegExp(`(${mine.map((m) => m.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`);
  return (
    <>
      {result.availability_text
        .split(pattern)
        .filter(Boolean)
        .map((part, i) =>
          mine.includes(part) ? (
            <span key={i} style={{ color: "var(--main)", fontWeight: 700 }}>
              {part}
            </span>
          ) : (
            part
          ),
        )}
    </>
  );
}
