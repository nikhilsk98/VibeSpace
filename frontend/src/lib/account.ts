/**
 * Everything on this device that belongs to one account, and what happens when the account changes.
 *
 * - guest -> account: the guest night (a session with no owner) is sent to that account once, then it is theirs.
 * - account -> signed out, or account -> another account: every trace of the old account is wiped (tonight, seen
 *   answers, match, earlier evenings, the deck, unsent swipes, cached server answers, account settings, the sign-in
 *   email) before anything is shown or sent for the next one.
 * - a stored night that belongs to a different account than the one signed in (an older version, a sign-out that
 *   never finished, a sign-out in another tab) is wiped, never sent.
 */
import type { QueryClient } from "@tanstack/react-query";
import { resetSwipeSync } from "@/lib/swipeSync";
import { useDeck } from "@/store/deck";
import { useSession } from "@/store/session";
import { useSettings } from "@/store/settings";

export const EMAIL_KEY = "vibespace-email-for-signin";

/** The account part of the settings, back to a new device's values (the tutorial stays seen). */
const ACCOUNT_DEFAULTS = { theme: "dark", autoplay: true, sound: false, services: [] as number[] } as const;

/** Wipe every piece of user state on this device. */
export function clearUserState(client?: QueryClient): void {
  resetSwipeSync();
  useSession.getState().resetFor(null);
  // a new generation: a deck answer still in flight for the old account is dropped when it lands
  useDeck.setState((d) => ({
    key: "",
    cards: [],
    meter: null,
    error: null,
    exhausted: false,
    loading: false,
    generation: d.generation + 1,
  }));
  useSettings.getState().apply({ ...ACCOUNT_DEFAULTS, services: [] });
  try {
    window.localStorage.removeItem(EMAIL_KEY);
  } catch {
    // storage blocked: nothing kept there either
  }
  client?.clear();
}

/**
 * The signed-in uid changed from `before` (undefined = the first answer after the page loaded) to `uid`.
 * Returns true when user state was wiped.
 */
export function accountChanged(
  before: string | null | undefined,
  uid: string | null,
  client?: QueryClient,
): boolean {
  const owner = useSession.getState().owner;
  const leftAccount = before != null && before !== uid; // signed out, or straight to another account
  const foreign = owner !== null && owner !== uid; // the stored night is another account's
  if (leftAccount || foreign) {
    clearUserState(client);
    return true;
  }
  if (before !== undefined && before !== uid) client?.clear(); // guest -> account: no guest answers carry over
  return false;
}
