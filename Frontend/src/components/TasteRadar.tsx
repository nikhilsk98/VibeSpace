/** Radar chart of the 12 Movie DNA dimensions, with an accessible table of the same values. */
import type { DnaScores } from "@/api/types";
import { DIMENSIONS, DIMENSION_LABELS, percent } from "@/lib/dna";
import { RADAR_SIZE, radarPoint } from "@/lib/radar";

export function TasteRadar({ dna, title = "Your taste" }: { dna: DnaScores; title?: string }) {
  const points = DIMENSIONS.map((d, i) => radarPoint(i, dna[d]).join(",")).join(" ");
  return (
    <figure className="mx-auto w-full max-w-md">
      <svg
        viewBox={`0 0 ${RADAR_SIZE} ${RADAR_SIZE}`}
        role="img"
        aria-labelledby="radar-title"
        className="h-auto w-full"
      >
        <title id="radar-title">{title}: radar of 12 Movie DNA dimensions</title>
        {[0.25, 0.5, 0.75, 1].map((ring) => (
          <polygon
            key={ring}
            points={DIMENSIONS.map((_, i) => radarPoint(i, ring).join(",")).join(" ")}
            className="fill-none stroke-slate-300 dark:stroke-slate-700"
          />
        ))}
        <polygon
          points={points}
          className="fill-violet-500/30 stroke-violet-600 dark:stroke-violet-400"
          strokeWidth={2}
        />
        {DIMENSIONS.map((d, i) => {
          const [x, y] = radarPoint(i, 1.28);
          return (
            <text
              key={d}
              x={x}
              y={y}
              textAnchor="middle"
              dominantBaseline="middle"
              className="fill-slate-700 text-[10px] dark:fill-slate-200"
            >
              {DIMENSION_LABELS[d]}
            </text>
          );
        })}
      </svg>
      <figcaption className="sr-only">
        <table>
          <caption>{title}</caption>
          <tbody>
            {DIMENSIONS.map((d) => (
              <tr key={d}>
                <th scope="row">{DIMENSION_LABELS[d]}</th>
                <td>{percent(dna[d])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </figcaption>
    </figure>
  );
}
