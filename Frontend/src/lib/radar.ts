/** Geometry of the taste radar (SVG coordinates). */
import { DIMENSIONS } from "./dna";

export const RADAR_SIZE = 300;
const C = RADAR_SIZE / 2;
const R = 105;

export function radarPoint(index: number, value: number, count = DIMENSIONS.length): [number, number] {
  const angle = (Math.PI * 2 * index) / count - Math.PI / 2;
  const r = R * Math.min(1, Math.max(0, value));
  return [C + r * Math.cos(angle), C + r * Math.sin(angle)];
}
