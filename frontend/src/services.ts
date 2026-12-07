/**
 * App-wide services: the API client and the sign-in service. The sign-in service is created from the server's
 * config (GET /api/config) on start; tests replace both with fakes through `setServices`.
 */
import { createApiClient, type ApiClient } from "@/api/client";
import { noAuth, type AuthService } from "@/lib/auth";
import { useSession } from "@/store/session";

let auth: AuthService = noAuth;
let api: ApiClient = createApiClient(
  "",
  () => auth.getIdToken(),
  () => useSession.getState().sessionId,
);

export function getApi(): ApiClient {
  return api;
}

export function getAuth(): AuthService {
  return auth;
}

export function setServices(next: { api?: ApiClient; auth?: AuthService }): void {
  if (next.auth) auth = next.auth;
  if (next.api) api = next.api;
}

/** Load the sign-in config and start Firebase when the server provides it (guest-only otherwise). */
export async function initAuth(): Promise<AuthService> {
  try {
    const config = await api.config();
    if (config.firebase) {
      const { createFirebaseAuth } = await import("@/lib/firebase");
      auth = createFirebaseAuth(config);
    }
  } catch {
    auth = noAuth;
  }
  return auth;
}
