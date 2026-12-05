/**
 * Firebase Auth, loaded lazily in its own chunk with the web config the server gives (GET /api/config): Google
 * (popup, falling back to a redirect when popups are blocked) and passwordless email links. Connects to the Auth
 * emulator when the server says so (local development and E2E tests only).
 */
import type { ClientConfig } from "@/api/types";
import type { AuthService } from "./auth";

declare global {
  interface Window {
    /** E2E only (Auth emulator): sign in as a test Google user without the popup. */
    __vibespaceTestSignIn?: (uid: string, name: string) => Promise<void>;
  }
}

export function createFirebaseAuth(config: ClientConfig): AuthService {
  const web = config.firebase;
  if (!web) throw new Error("no firebase config");
  const loaded = (async () => {
    const [{ initializeApp }, auth] = await Promise.all([import("firebase/app"), import("firebase/auth")]);
    const app = initializeApp({
      apiKey: web.apiKey,
      authDomain: web.authDomain,
      projectId: web.projectId,
      ...(web.appId ? { appId: web.appId } : {}),
    });
    const instance = auth.initializeAuth(app, {
      persistence: [auth.indexedDBLocalPersistence, auth.browserLocalPersistence],
      popupRedirectResolver: auth.browserPopupRedirectResolver,
    });
    if (config.auth_emulator_host) {
      auth.connectAuthEmulator(instance, `http://${config.auth_emulator_host}`, { disableWarnings: true });
      window.__vibespaceTestSignIn = async (uid, name) => {
        const fake = JSON.stringify({ sub: uid, email: `${uid}@example.com`, name, email_verified: true });
        await auth.signInWithCredential(instance, auth.GoogleAuthProvider.credential(fake));
      };
    }
    return { auth, instance };
  })();

  return {
    available: true,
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
      const provider = new auth.GoogleAuthProvider();
      try {
        await auth.signInWithPopup(instance, provider);
      } catch (error) {
        const code = (error as { code?: string }).code ?? "";
        if (code.includes("popup-blocked") || code.includes("operation-not-supported")) {
          await auth.signInWithRedirect(instance, provider);
          return;
        }
        throw error;
      }
    },
    async sendEmailLink(email, returnUrl) {
      const { auth, instance } = await loaded;
      await auth.sendSignInLinkToEmail(instance, email, { url: returnUrl, handleCodeInApp: true });
    },
    async isEmailLink(url) {
      const { auth, instance } = await loaded;
      return auth.isSignInWithEmailLink(instance, url);
    },
    async completeEmailLink(email, url) {
      const { auth, instance } = await loaded;
      await auth.signInWithEmailLink(instance, email, url);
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
