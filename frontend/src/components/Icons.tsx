/** Stroke icons from the mockup (24x24, currentColor). */
const PATHS = {
  undo: "M9 14L4 9l5-5M4 9h11a5 5 0 010 10h-3",
  x: "M18 6L6 18M6 6l12 12",
  star: "M12 2l3.1 6.3 6.9 1-5 4.8 1.2 6.9-6.2-3.2-6.2 3.2 1.2-6.9-5-4.8 6.9-1z",
  heart:
    "M20.8 4.6a5.5 5.5 0 00-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 00-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 000-7.8z",
  eye: "M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8zM12 9a3 3 0 100 6 3 3 0 000-6z",
  bookmark: "M19 21l-7-5-7 5V5a2 2 0 012-2h10a2 2 0 012 2z",
  share: "M4 12v8h16v-8M12 3v13M7 8l5-5 5 5",
  down: "M6 9l6 6 6-6",
  sound: "M11 5L6 9H2v6h4l5 4V5zM15.5 8.5a5 5 0 010 7",
  mute: "M11 5L6 9H2v6h4l5 4V5zM22 9l-6 6M16 9l6 6",
  play: "M8 5v14l11-7z",
  swipe: "M4 6h16v12H4zM9 10l3 3 3-3",
  matches: "M12 21s-7-4.4-9.5-9A5.5 5.5 0 0112 6a5.5 5.5 0 019.5 6C19 16.6 12 21 12 21z",
  profile: "M12 12a4 4 0 100-8 4 4 0 000 8zM4 21a8 8 0 0116 0",
  replay: "M3 12a9 9 0 109-9 9.7 9.7 0 00-6.7 2.8L3 8M3 3v5h5",
  pause: "M7 5v14M17 5v14",
  expand: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({
  name,
  filled = false,
  className,
}: {
  name: IconName;
  filled?: boolean;
  className?: string;
}) {
  return (
    <svg
      viewBox="0 0 24 24"
      aria-hidden="true"
      className={className}
      style={filled ? { fill: "currentColor" } : undefined}
    >
      <path d={PATHS[name]} />
    </svg>
  );
}

/** The "play" triangle on main-colour buttons (filled). */
export function PlayIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true">
      <path d={PATHS.play} fill="currentColor" />
    </svg>
  );
}
