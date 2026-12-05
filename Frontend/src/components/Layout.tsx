import { NavLink, Outlet } from "react-router-dom";
import { ThemeToggle } from "./ThemeToggle";

const links = [
  { to: "/mood", label: "Discover" },
  { to: "/rooms", label: "Rooms" },
  { to: "/profile", label: "Profile" },
  { to: "/settings", label: "Settings" },
];

export function Layout() {
  return (
    <div className="min-h-dvh">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:rounded focus:bg-white focus:p-2 focus:text-black"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-950/90">
        <nav
          aria-label="Main"
          className="mx-auto flex max-w-3xl flex-wrap items-center gap-x-0.5 gap-y-1 px-3 py-2 sm:gap-x-1"
        >
          <NavLink
            to="/mood"
            className="mr-auto text-lg font-extrabold tracking-tight text-violet-700 dark:text-violet-300"
          >
            VibeSpace
          </NavLink>
          {links.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              className={({ isActive }) =>
                `rounded-lg px-2 py-1.5 text-sm sm:px-2.5 font-medium ${isActive ? "bg-violet-100 text-violet-800 dark:bg-violet-900 dark:text-violet-100" : "text-slate-700 hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-800"}`
              }
            >
              {l.label}
            </NavLink>
          ))}
          <ThemeToggle />
        </nav>
      </header>
      <main id="main" className="mx-auto max-w-3xl px-4 py-6">
        <Outlet />
      </main>
    </div>
  );
}
