/** Columns of real TMDB posters drifting slowly in opposite directions (still with reduced motion). */
import { useQuery } from "@tanstack/react-query";
import { getApi } from "@/services";

export function PosterWall({ columns }: { columns: number }) {
  const { data } = useQuery({
    queryKey: ["posters"],
    queryFn: () => getApi().posters(),
    staleTime: 3_600_000,
  });
  const posters = data?.posters ?? [];
  const perColumn = 6;
  return (
    <div className="wall" aria-hidden="true" data-testid="poster-wall">
      {Array.from({ length: columns }, (_, c) => {
        const tiles = Array.from({ length: perColumn }, (_, i) =>
          posters.length ? posters[(c * perColumn + i) % posters.length] : null,
        );
        const offset = c % 3 === 1 ? -60 : c % 3 === 2 ? -20 : 0;
        return (
          <div key={c} className={`col ${c % 2 === 1 ? "d" : ""}`} style={{ marginTop: offset }}>
            {[...tiles, ...tiles].map((src, i) => (
              <div className="tile" key={i}>
                {src ? (
                  <img
                    src={src}
                    alt=""
                    loading={i < 4 ? "eager" : "lazy"}
                    decoding="async"
                    width={200}
                    height={300}
                  />
                ) : null}
              </div>
            ))}
          </div>
        );
      })}
    </div>
  );
}
