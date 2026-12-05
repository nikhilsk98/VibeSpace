/** Device settings, kept in localStorage for guests and signed-in users (synced to /api/me when signed in). */
import { create } from "zustand";
import { persist } from "zustand/middleware";

export type Theme = "dark" | "light";

export interface SettingsState {
  theme: Theme;
  autoplay: boolean;
  sound: boolean;
  services: number[];
  tutorialSeen: boolean;
  setTheme(theme: Theme): void;
  setAutoplay(on: boolean): void;
  setSound(on: boolean): void;
  setServices(ids: number[]): void;
  toggleService(id: number): void;
  setTutorialSeen(seen: boolean): void;
  apply(values: Partial<Pick<SettingsState, "theme" | "autoplay" | "sound" | "services">>): void;
}

export const useSettings = create<SettingsState>()(
  persist(
    (set) => ({
      theme: "dark",
      autoplay: true,
      sound: false,
      services: [],
      tutorialSeen: false,
      setTheme: (theme) => set({ theme }),
      setAutoplay: (autoplay) => set({ autoplay }),
      setSound: (sound) => set({ sound }),
      setServices: (services) => set({ services: [...new Set(services)] }),
      toggleService: (id) =>
        set((s) => ({
          services: s.services.includes(id) ? s.services.filter((x) => x !== id) : [...s.services, id],
        })),
      setTutorialSeen: (tutorialSeen) => set({ tutorialSeen }),
      apply: (values) => set(values),
    }),
    { name: "vibespace-settings", version: 1 },
  ),
);
