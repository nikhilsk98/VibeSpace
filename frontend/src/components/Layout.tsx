/** The app frame: top navigation on laptops, bottom tabs on phones (Swipe, Matches, Profile). */
import type { ReactNode } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { useAuth } from "@/store/auth";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

/** The VibeSpace logo (design/logo): the horizontal lockup, or just the mark where space is tight (`mark`).
 *  The on-light files are used in light mode; the files themselves are never recolored. */
export function Wordmark({ to = "/", mark = false }: { to?: string; mark?: boolean }) {
  const tone = useSettings((s) => s.theme) === "light" ? "on-light" : "on-dark";
  const src = mark
    ? `/assets/logo/vibespace-mark-color-${tone}.svg`
    : `/assets/logo/vibespace-lockup-horizontal-${tone}.svg`;
  return (
    <Link to={to} className={mark ? "wm wm-mark" : "wm"} aria-label="VibeSpace home">
      <img src={src} alt="" />
    </Link>
  );
}

/** The mood check and movie details belong to the Swipe tab, the match screen to Matches. */
function useTabClass() {
  const { pathname } = useLocation();
  return (to: string) =>
    ({ isActive }: { isActive: boolean }) =>
      isActive ||
      (to === "/swipe" && (pathname === "/mood" || pathname.startsWith("/movie/"))) ||
      (to === "/matches" && pathname === "/match")
        ? "active"
        : "";
}

const TABS = [
  { to: "/swipe", label: "Swipe" },
  { to: "/matches", label: "Matches" },
  { to: "/profile", label: "Profile" },
] as const;

export function Tabs() {
  const cls = useTabClass();
  return (
    <nav className="tabs" aria-label="Main">
      {TABS.map((t) => (
        <NavLink key={t.to} to={t.to} className={cls(t.to)}>
          {t.label}
        </NavLink>
      ))}
    </nav>
  );
}

/** Signed-in avatar, or the Sign in button (opens the sheet) / the "Guest mode" pill. */
export function Who({ guest = "signin" }: { guest?: "signin" | "pill" }) {
  const user = useAuth((s) => s.user);
  const openSignIn = useUi((s) => s.openSignIn);
  if (user) {
    const letter = (user.displayName || user.email || "?").trim()[0]?.toUpperCase() ?? "?";
    return (
      <Link to="/profile" className="av sm" aria-label="Profile" style={{ textDecoration: "none" }}>
        {user.photoURL ? <img src={user.photoURL} alt="" referrerPolicy="no-referrer" /> : letter}
      </Link>
    );
  }
  if (guest === "pill") return <span className="pill">Guest mode</span>;
  return (
    <button type="button" className="signin" onClick={() => openSignIn()}>
      Sign in
    </button>
  );
}

export function LaptopHeader({ nav = true, right }: { nav?: boolean; right?: ReactNode }) {
  const cls = useTabClass();
  return (
    <header className="lhd">
      <Wordmark />
      {nav ? (
        <nav aria-label="Main">
          {TABS.map((t) => (
            <NavLink key={t.to} to={t.to} className={cls(t.to)}>
              {t.label}
            </NavLink>
          ))}
        </nav>
      ) : null}
      <span className="right">{right ?? <Who />}</span>
    </header>
  );
}

/** Page frame: laptop header + content + phone tabs. */
export function Frame({
  children,
  tabs = true,
  header,
  className = "",
}: {
  children: ReactNode;
  tabs?: boolean;
  header?: ReactNode;
  className?: string;
}) {
  return (
    <div className={`shell ${className}`}>
      {header ?? <LaptopHeader />}
      <main id="main" className="flex min-h-0 flex-1 flex-col">
        {children}
      </main>
      {tabs ? <Tabs /> : null}
    </div>
  );
}
