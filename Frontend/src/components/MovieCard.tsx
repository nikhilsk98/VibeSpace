import type { Card } from "@/api/types";
import { DIMENSION_LABELS, percent } from "@/lib/dna";

/** Poster, title, year, genres, why it matches (top 3 dimensions) and a trailer link. */
export function MovieCard({ card, priority = false }: { card: Card; priority?: boolean }) {
  const year = card.year ? ` (${card.year})` : "";
  return (
    <article
      aria-label={`${card.title}${year}`}
      className="flex h-full flex-col overflow-hidden rounded-3xl bg-white shadow-xl ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-800"
    >
      <div className="relative aspect-[2/3] max-h-[52vh] w-full bg-gradient-to-br from-violet-500 to-fuchsia-500">
        {card.poster_url ? (
          <img
            src={card.poster_url}
            alt={`Poster of ${card.title}`}
            width={342}
            height={513}
            loading={priority ? "eager" : "lazy"}
            fetchPriority={priority ? "high" : "auto"}
            decoding="async"
            className="h-full w-full object-cover"
            draggable={false}
          />
        ) : (
          <div className="flex h-full items-center justify-center p-6 text-center text-2xl font-bold text-white">
            {card.title}
          </div>
        )}
        <span className="absolute right-3 top-3 rounded-full bg-black/70 px-3 py-1 text-sm font-semibold text-white">
          {percent(card.match_score)} match
        </span>
      </div>
      <div className="flex flex-1 flex-col gap-2 p-4">
        <h2 className="text-xl font-bold leading-tight">
          {card.title}
          <span className="font-normal text-slate-500 dark:text-slate-400">{year}</span>
        </h2>
        <ul aria-label="Genres" className="flex flex-wrap gap-1.5">
          {(card.genres ?? []).slice(0, 4).map((g) => (
            <li
              key={g}
              className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs capitalize dark:bg-slate-800"
            >
              {g.replace(/_/g, " ")}
            </li>
          ))}
        </ul>
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
            Why it matches
          </h3>
          <ul className="mt-1 space-y-0.5 text-sm">
            {card.why.slice(0, 3).map((r) => (
              <li key={r.dimension}>
                <span className="font-medium">
                  {DIMENSION_LABELS[r.dimension as keyof typeof DIMENSION_LABELS] ?? r.dimension}
                </span>{" "}
                {percent(r.movie_score)}{" "}
                <span className="text-slate-500 dark:text-slate-400">(mood wants {percent(r.target)})</span>
              </li>
            ))}
          </ul>
        </div>
        {card.trailer_url && (
          <a
            href={card.trailer_url}
            target="_blank"
            rel="noreferrer noopener"
            className="mt-auto text-sm font-semibold text-violet-700 underline-offset-2 hover:underline dark:text-violet-300"
          >
            Watch trailer<span className="sr-only"> for {card.title} (opens in a new tab)</span>
          </a>
        )}
      </div>
    </article>
  );
}
