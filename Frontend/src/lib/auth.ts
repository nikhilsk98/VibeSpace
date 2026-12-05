/**
 * Authentication behind a small interface so screens and tests do not depend on Firebase directly.
 * `createFirebaseAuth` loads the Firebase SDK lazily (its own chunk) and connects to the Auth emulator
 * when `authEmulatorHost` is set (local development and E2E tests).
 */
import type { AppConfig } from "@/config";

export interface AuthUser {
  uid: string;
  displayName: string | null;
  email: string | null;
  photoURL: string | null;
}

export interface AuthService {
  /** Subscribe to sign-in state; returns an unsubscribe function. */
  onChange(listener: (user: AuthUser | null) => void): () => void;
  signInWithGoogle(): Promise<void>;
  signOut(): Promise<void>;
  /** The current Firebase ID token (refreshed by the SDK when needed), or null when signed out. */
  getIdToken(): Promise<string | null>;
}

declare global {
  interface Window {
    /** E2E only (Auth emulator): sign in as a test Google user without the popup. */
    __vibespaceTestSignIn?: (uid: string, name: string) => Promise<void>;
  }
}

export function createFirebaseAuth(config: AppConfig): AuthService {
  const loaded = (async () => {
    const [{ initializeApp }, auth] = await Promise.all([import("firebase/app"), import("firebase/auth")]);
    const app = initializeApp(config.firebase);
    const instance = auth.getAuth(app);
    if (config.authEmulatorHost) {
      auth.connectAuthEmulator(instance, `http://${config.authEmulatorHost}`, { disableWarnings: true });
      window.__vibespaceTestSignIn = async (uid, name) => {
        const fake = JSON.stringify({ sub: uid, email: `${uid}@example.com`, name, email_verified: true });
        await auth.signInWithCredential(instance, auth.GoogleAuthProvider.credential(fake));
      };
    }
    return { auth, instance };
  })();

  return {
    onChange(listener) {
      let unsubscribe: () => void = () => undefined;
      let active = true;
      void loaded.then(({ auth, instance }) => {
        if (!active) return;
        unsubscribe = auth.onIdTokenChanged(instance, (u) =>
          listener(
            u ? { uid: u.uid, displayName: u.displayName, email: u.email, photoURL: u.photoURL } : null,
          ),
        );
      });
      return () => {
        active = false;
        unsubscribe();
      };
    },
    async signInWithGoogle() {
      const { auth, instance } = await loaded;
      await auth.signInWithPopup(instance, new auth.GoogleAuthProvider());
    },
    async signOut() {
      const { auth, instance } = await loaded;
      await auth.signOut(instance);
    },
    async getIdToken() {
      const { instance } = await loaded;
      return instance.currentUser ? instance.currentUser.getIdToken() : null;
    },
  };
}
