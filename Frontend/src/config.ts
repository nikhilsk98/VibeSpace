/** Runtime configuration from Vite environment variables (all public client values, never secrets). */
export interface FirebaseConfig {
  apiKey: string;
  authDomain: string;
  projectId: string;
  appId: string;
}

export interface AppConfig {
  apiBaseUrl: string;
  firebase: FirebaseConfig;
  /** host:port of the Firebase Auth emulator, or null in production */
  authEmulatorHost: string | null;
}

type Env = Partial<Record<keyof ImportMetaEnv, string | undefined>>;

/** Read and validate the configuration; missing values fall back to the local demo setup. */
export function readConfig(env: Env = import.meta.env): AppConfig {
  const base = (env.VITE_API_BASE_URL ?? "http://localhost:8787").replace(/\/+$/, "");
  const projectId = env.VITE_FIREBASE_PROJECT_ID ?? "demo-vibespace";
  return {
    apiBaseUrl: base,
    firebase: {
      apiKey: env.VITE_FIREBASE_API_KEY ?? "demo-api-key",
      authDomain: env.VITE_FIREBASE_AUTH_DOMAIN ?? `${projectId}.firebaseapp.com`,
      projectId,
      appId: env.VITE_FIREBASE_APP_ID ?? "demo-app-id",
    },
    authEmulatorHost: env.VITE_FIREBASE_AUTH_EMULATOR_HOST?.trim() || null,
  };
}
