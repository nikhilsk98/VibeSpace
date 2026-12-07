/**
 * The match meter on the deck. Newer APIs send `meter: { percent, ready, reason, components }` and decide when the
 * match is ready; older ones send `{ percent, ready, lead }` from likes x4 + super likes x8, which the browser can
 * work out itself. `serverMeter` keeps only the newer shape, so an older API falls back to the local count.
 */
import { METER_READY, meterPercent, type SwipeRecord } from "@/store/session";

export interface MeterView {
  percent: number;
  ready: boolean;
  /** One sentence on why the meter is where it is (newer APIs only). */
  reason: string | null;
  /** True when the API decided (newer shape), false for the local likes count. */
  server: boolean;
}

/** The API's meter when it has the newer shape (`reason` and `components`), otherwise null. */
export function serverMeter(raw: unknown): MeterView | null {
  if (!raw || typeof raw !== "object") return null;
  const m = raw as { percent?: unknown; ready?: unknown; reason?: unknown; components?: unknown };
  if (typeof m.percent !== "number" || !Number.isFinite(m.percent) || typeof m.ready !== "boolean")
    return null;
  if (typeof m.reason !== "string" || !m.components || typeof m.components !== "object") return null;
  const percent = Math.max(0, Math.min(100, Math.round(m.percent)));
  return { percent, ready: m.ready, reason: m.reason.trim() || null, server: true };
}

/** What the deck shows: the API's meter when it has one, else likes x4 + super likes x8 (ready at 75%). */
export function meterView(swipes: readonly SwipeRecord[], server: MeterView | null): MeterView {
  if (server) return server;
  const percent = meterPercent(swipes);
  return { percent, ready: percent >= METER_READY, reason: null, server: false };
}
