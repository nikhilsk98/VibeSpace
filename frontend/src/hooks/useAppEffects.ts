/** App-wide effects: theme on <html>, sign-in state, guest -> signed-in sync, server settings. */
import { useEffect } from "react";
import { shownPercent } from "@/lib/percent";
import { getApi, getAuth, initAuth } from "@/services";
import { useAuth } from "@/store/auth";
import { useSession } from "@/store/session";
import { useSettings } from "@/store/settings";

export function useTheme(): void {
  const theme = useSettings((s) => s.theme);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", theme === "light" ? "#F3F5FA" : "#03050C");
  }, [theme]);
}

/** Start sign-in, then keep the auth store current. */
export function useAuthBridge(): void {
  const set = useAuth((s) => s.set);
  const setAvailable = useAuth((s) => s.setAvailable);
  useEffect(() => {
    let unsubscribe: () => void = () => undefined;
    let active = true;
    void initAuth().then((auth) => {
      if (!active) return;
      setAvailable(auth.available);
      unsubscribe = auth.onChange((user) => set(user));
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, [set, setAvailable]);
}

/** On sign-in: send tonight's guest swipes once, then load (or seed) the account settings. */
export async function syncAfterSignIn(uid: string): Promise<void> {
  const api = getApi();
  const session = useSession.getState();
  const settings = useSettings.getState();
  if (session.syncedUid !== uid) {
    const swipes = session.swipes
      .filter((s) => s.action !== "seen")
      .map((s) => ({ movie_id: s.id, action: s.action as "like" | "superlike" | "pass" }));
    const match = session.match
      ? {
          movie_id: session.match.result.movie.id,
          moods: session.match.moods,
          match_percent: shownPercent(session.match.result.movie.id, session.match.result.match_percent),
          ...(session.feeling ? { feeling: session.feeling } : {}),
        }
      : null;
    if (swipes.length || session.seen.length || match) {
      await api.swipes({
        swipes,
        moods: session.moods.length ? session.moods : ["cozy"],
        ...(session.feeling ? { feeling: session.feeling } : {}),
        seen: session.seen,
        match,
        guest_sync: true,
      });
    }
    useSession.getState().markSynced(uid);
  }
  const me = await api.me();
  if (!me.services.length && settings.services.length) {
    await api.updateMe({ services: settings.services });
  } else {
    useSettings.getState().apply({ services: me.services });
  }
  useSettings.getState().apply({ theme: me.theme, autoplay: me.trailer_autoplay, sound: me.trailer_sound });
}

export function useAccountSync(): void {
  const user = useAuth((s) => s.user);
  useEffect(() => {
    if (!user) return;
    void syncAfterSignIn(user.uid).catch(() => undefined);
  }, [user]);
}

export { getAuth };
