import { beforeEach, describe, expect, it, vi } from "vitest";
import { readConfig } from "@/config";

const authMocks = vi.hoisted(() => {
  const user = {
    uid: "u1",
    displayName: "Ada",
    email: "a@x",
    photoURL: null,
    getIdToken: vi.fn(async () => "id-token"),
  };
  const instance: { currentUser: typeof user | null } = { currentUser: null };
  let listener: ((u: typeof user | null) => void) | null = null;
  return {
    user,
    instance,
    emit: (u: typeof user | null) => listener?.(u),
    getAuth: vi.fn(() => instance),
    connectAuthEmulator: vi.fn(),
    onIdTokenChanged: vi.fn((_i: unknown, l: (u: typeof user | null) => void) => {
      listener = l;
      return vi.fn();
    }),
    signInWithPopup: vi.fn(async () => {
      instance.currentUser = user;
    }),
    signInWithCredential: vi.fn(async () => undefined),
    signOut: vi.fn(async () => {
      instance.currentUser = null;
    }),
    GoogleAuthProvider: Object.assign(vi.fn(), { credential: vi.fn((t: string) => ({ t })) }),
  };
});

vi.mock("firebase/app", () => ({ initializeApp: vi.fn(() => ({})) }));
vi.mock("firebase/auth", () => authMocks);

import { createFirebaseAuth } from "@/lib/auth";

describe("createFirebaseAuth", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    authMocks.instance.currentUser = null;
    delete window.__vibespaceTestSignIn;
  });

  it("signs in with Google, reports the user, returns tokens and signs out", async () => {
    const auth = createFirebaseAuth(readConfig({}));
    const seen: unknown[] = [];
    const stop = auth.onChange((u) => seen.push(u));
    await expect(auth.getIdToken()).resolves.toBeNull();
    await auth.signInWithGoogle();
    authMocks.emit(authMocks.user);
    authMocks.emit(null);
    await expect(auth.getIdToken()).resolves.toBe("id-token");
    await auth.signOut();
    expect(seen).toEqual([{ uid: "u1", displayName: "Ada", email: "a@x", photoURL: null }, null]);
    expect(authMocks.connectAuthEmulator).not.toHaveBeenCalled();
    expect(window.__vibespaceTestSignIn).toBeUndefined();
    stop();
  });

  it("connects to the emulator and exposes the E2E sign-in helper", async () => {
    const auth = createFirebaseAuth(readConfig({ VITE_FIREBASE_AUTH_EMULATOR_HOST: "127.0.0.1:9099" }));
    await auth.getIdToken();
    expect(authMocks.connectAuthEmulator).toHaveBeenCalledWith(authMocks.instance, "http://127.0.0.1:9099", {
      disableWarnings: true,
    });
    await window.__vibespaceTestSignIn?.("alice", "Alice");
    expect(authMocks.signInWithCredential).toHaveBeenCalled();
    const [credentialJson] = authMocks.GoogleAuthProvider.credential.mock.calls[0] ?? [];
    expect(JSON.parse(String(credentialJson)).sub).toBe("alice");
  });

  it("does not subscribe after an early unsubscribe", async () => {
    const auth = createFirebaseAuth(readConfig({}));
    auth.onChange(() => undefined)();
    await auth.getIdToken();
    expect(authMocks.onIdTokenChanged).not.toHaveBeenCalled();
  });
});
