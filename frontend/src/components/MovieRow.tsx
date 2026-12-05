/** One list row (Matches, liked tonight): poster, title, "year · availability" or a note, an icon, the match %. */
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import type { Card } from "@/api/types";
import { AvailabilityLine } from "@/components/AvailabilityLine";
import { moviePath } from "@/lib/format";

export function MovieRow({
  movie,
  note,
  icon,
  percent,
  action,
}: {
  movie: Card;
  note?: ReactNode;
  icon?: ReactNode;
  percent?: number;
  action?: ReactNode;
}) {
  return (
    <li className="it-row">
      <Link to={moviePath(movie)} className="it">
        <span className="ps">
          {movie.poster_url ? <img src={movie.poster_url} alt="" loading="lazy" /> : null}
        </span>
        <div>
          <strong>{movie.title}</strong>
          <small>{note ?? <YearAvailability movie={movie} />}</small>
        </div>
        {icon}
        {percent !== undefined ? <em>{percent}%</em> : null}
      </Link>
      {action}
    </li>
  );
}

/** "2016 · Prime Video ✓" with the person's services in Cobalt. */
export function YearAvailability({ movie }: { movie: Card }) {
  const summary = movie.availability_summary;
  const text = summary.charAt(0).toUpperCase() + summary.slice(1);
  return (
    <>
      {movie.year ? `${movie.year} · ` : ""}
      <AvailabilityLine result={{ availability_text: text, movie }} />
    </>
  );
}
