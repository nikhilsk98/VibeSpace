/** The taste read: how much the likes so far tell us (4 per like, 8 per super like; the match shows at 75%). It is
 *  progress, not the match score, so it is not called "match". Reveal now or keep swiping. */
import { Sheet } from "@/components/Sheet";

export function MeterBar({ percent }: { percent: number }) {
  return (
    <div
      className="lmeter"
      role="progressbar"
      aria-label="Taste read"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={percent}
    >
      <b style={{ width: `${percent}%` }} />
      <u />
    </div>
  );
}

export function MeterSheet({
  percent,
  onReveal,
  onClose,
}: {
  percent: number;
  onReveal: () => void;
  onClose: () => void;
}) {
  return (
    <Sheet label="Taste read" onClose={onClose} className="meter-sheet">
      <h2>
        We&apos;ve read <span style={{ color: "var(--main)" }}>{percent}%</span> of your taste
      </h2>
      <MeterBar percent={percent} />
      <p style={{ margin: 0, fontSize: 13 }}>
        Every like and super like tells us more about your taste. At 75% we reveal your match automatically,
        but you can see it now or keep swiping as long as you like.
      </p>
      <button type="button" className="cta" onClick={onReveal}>
        Reveal my match now
      </button>
      <button type="button" className="s5later" onClick={onClose}>
        Keep swiping
      </button>
    </Sheet>
  );
}
