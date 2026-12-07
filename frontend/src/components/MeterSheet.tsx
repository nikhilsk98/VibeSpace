/** "Your match is N% ready" (the match meter: 4 per like, 8 per super like; the match shows at 75%): reveal now or
 *  keep swiping. */
import { Sheet } from "@/components/Sheet";

export function MeterBar({ percent }: { percent: number }) {
  return (
    <div
      className="lmeter"
      role="progressbar"
      aria-label="Match meter"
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
  reason = null,
  server = false,
  onReveal,
  onClose,
}: {
  percent: number;
  /** One sentence from the API on why the meter is where it is. */
  reason?: string | null;
  /** The API decides when the match is ready (newer APIs) rather than the 75% likes count. */
  server?: boolean;
  onReveal: () => void;
  onClose: () => void;
}) {
  return (
    <Sheet label="Match meter" onClose={onClose} className="meter-sheet">
      <h2>
        Your match is <span style={{ color: "var(--main)" }}>{percent}%</span> ready
      </h2>
      <MeterBar percent={percent} />
      {reason ? (
        <p className="meter-reason" data-testid="meter-reason">
          {reason}
        </p>
      ) : null}
      <p style={{ margin: 0, fontSize: 13 }}>
        {server
          ? "Every swipe helps us find your best movie. When we're confident we reveal it automatically, but you can see it now or keep swiping as long as you like."
          : "Every like and super like helps us find your best movie. At 75% we reveal it automatically, but you can see it now or keep swiping as long as you like."}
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
