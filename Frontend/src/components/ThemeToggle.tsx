import { useThemeStore, type Theme } from "@/store/theme";

const NEXT: Record<Theme, Theme> = { system: "dark", dark: "light", light: "system" };
const LABEL: Record<Theme, string> = { system: "System theme", dark: "Dark theme", light: "Light theme" };
const ICON: Record<Theme, string> = { system: "◐", dark: "☾", light: "☀" };

export function ThemeToggle() {
  const { theme, setTheme } = useThemeStore();
  return (
    <button
      type="button"
      onClick={() => setTheme(NEXT[theme])}
      className="rounded-lg px-2 py-1.5 text-sm sm:px-2.5 hover:bg-slate-100 dark:hover:bg-slate-800"
      aria-label={`${LABEL[theme]} (change)`}
      title={LABEL[theme]}
    >
      <span aria-hidden="true">{ICON[theme]}</span>
    </button>
  );
}
