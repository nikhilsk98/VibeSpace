/** Sign-in behind a small interface, so screens and tests never depend on Firebase directly. */
export interface AuthUser {
  uid: string;
  displayName: string | null;
  email: string | null;
  photoURL: string | null;
}

export interface AuthService {
  /** False when the server has no sign-in config (the app then runs guest-only). */
  readonly available: boolean;
  onChange(listener: (user: AuthUser | null) => void): () => void;
  signInWithGoogle(): Promise<void>;
  /** Email a passwordless sign-in link that returns to ``returnUrl``. */
  sendEmailLink(email: string, returnUrl: string): Promise<void>;
  isEmailLink(url: string): Promise<boolean>;
  completeEmailLink(email: string, url: string): Promise<void>;
  signOut(): Promise<void>;
  getIdToken(): Promise<string | null>;
}

/** Guest-only stand-in (no sign-in config from the server). */
export const noAuth: AuthService = {
  available: false,
  onChange(listener) {
    listener(null);
    return () => undefined;
  },
  signInWithGoogle: () => Promise.reject(new Error("Sign-in is not available right now.")),
  sendEmailLink: () => Promise.reject(new Error("Sign-in is not available right now.")),
  isEmailLink: () => Promise.resolve(false),
  completeEmailLink: () => Promise.reject(new Error("Sign-in is not available right now.")),
  signOut: () => Promise.resolve(),
  getIdToken: () => Promise.resolve(null),
};

/** Friendly text for an auth error. */
export function authErrorText(error: unknown): string {
  const code = (error as { code?: string } | null)?.code ?? "";
  if (code.includes("popup-closed") || code.includes("cancelled-popup"))
    return "Sign-in was closed before it finished.";
  if (code.includes("invalid-email")) return "That email address doesn't look right.";
  if (code.includes("invalid-action-code") || code.includes("expired-action-code"))
    return "This sign-in link has expired or was already used. Ask for a new one.";
  if (code.includes("network")) return "You seem to be offline. Check your connection and try again.";
  if (code.includes("too-many-requests")) return "Too many tries. Wait a minute and try again.";
  if (code.includes("unauthorized-domain") || code.includes("operation-not-allowed"))
    return "This sign-in method isn't available here yet. Use the other option or keep guest mode.";
  return error instanceof Error && error.message && !error.message.startsWith("Firebase")
    ? error.message
    : "Sign-in didn't work. Try again.";
}
