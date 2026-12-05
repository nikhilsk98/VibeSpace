/** Match ring (card corner) and the small meter ring (top bar). */
export function MatchRing({ percent, size = 44 }: { percent: number; size?: number }) {
  const r = size * 0.41;
  const c = 2 * Math.PI * r;
  const stroke = size * 0.08;
  return (
    <div className="ring" style={{ width: size, height: size }} role="img" aria-label={`${percent}% match`}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="rgba(107,147,255,.2)"
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="#6B93FF"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${((percent / 100) * c).toFixed(1)} ${c.toFixed(1)}`}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
        />
      </svg>
      <span aria-hidden="true">{percent}%</span>
    </div>
  );
}

export function MeterRing({ percent }: { percent: number }) {
  const c = 2 * Math.PI * 7;
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <circle cx="9" cy="9" r="7" fill="none" stroke="rgba(107,147,255,.2)" strokeWidth="2.5" />
      <circle
        cx="9"
        cy="9"
        r="7"
        fill="none"
        stroke="var(--main)"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeDasharray={`${((Math.min(100, percent) / 100) * c).toFixed(1)} ${c.toFixed(1)}`}
        transform="rotate(-90 9 9)"
      />
    </svg>
  );
}
