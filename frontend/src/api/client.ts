/**
 * Typed client of the app API (`/api`, same origin: FastAPI serves this app). Every request carries a request id;
 * signed-in calls attach the Firebase ID token. Errors use the API's error model `{error: {code, message}}`.
 */
import type {
  ClientConfig,
  EventRequest,
  History,
  MatchRecord,
  MatchRequest,
  MatchResponse,
  Me,
  MeUpdate,
  MoodsResponse,
  MovieDetails,
  OptionalSessionState,
  PostersResponse,
  RecommendationsRequest,
  RecommendationsResponse,
  SavedItem,
  SavedList,
  SeenRating,
  ServicesResponse,
  SessionState,
  ShareRequest,
  ShareResponse,
  SimilarResponse,
  SwipeBatch,
  SwipeBatchResult,
  ApiHealth,
} from "./types";

export type TokenProvider = () => Promise<string | null>;
/** Tonight's guest session id, sent as `X-Session-ID` so the API can tie a guest's requests together. */
export type SessionIdProvider = () => string | null;
type Method = "GET" | "POST" | "PUT" | "DELETE";

/** An API error with the server's code and message. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export function requestId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `req-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function errorOf(status: number, body: unknown): ApiError {
  if (body && typeof body === "object" && "error" in body) {
    const e = (body as { error: { code?: unknown; message?: unknown } }).error;
    if (e && typeof e === "object") {
      return new ApiError(
        status,
        typeof e.code === "string" ? e.code : "error",
        typeof e.message === "string" && e.message ? e.message : `Request failed (${status})`,
      );
    }
  }
  return new ApiError(status, status >= 500 ? "unavailable" : "error", `Request failed (${status})`);
}

export interface ApiClient {
  health(): Promise<ApiHealth>;
  config(): Promise<ClientConfig>;
  moods(): Promise<MoodsResponse>;
  services(): Promise<ServicesResponse>;
  posters(): Promise<PostersResponse>;
  recommendations(body: RecommendationsRequest): Promise<RecommendationsResponse>;
  match(body: SessionState): Promise<MatchResponse>;
  movie(idOrSlug: string | number, body: OptionalSessionState): Promise<MovieDetails>;
  similar(idOrSlug: string | number, body: SessionState): Promise<SimilarResponse>;
  share(body: ShareRequest): Promise<ShareResponse>;
  event(body: EventRequest): Promise<void>;
  me(): Promise<Me>;
  updateMe(body: MeUpdate): Promise<Me>;
  deleteMe(): Promise<void>;
  resetTaste(): Promise<void>;
  saved(): Promise<SavedList>;
  save(movieId: number): Promise<SavedItem>;
  unsave(movieId: number): Promise<void>;
  history(): Promise<History>;
  addMatch(body: MatchRequest): Promise<MatchRecord>;
  swipes(body: SwipeBatch): Promise<SwipeBatchResult>;
  clearTonight(): Promise<void>;
  seen(movieId: number, rating: SeenRating | null): Promise<void>;
}

export function createApiClient(
  baseUrl = "",
  getToken: TokenProvider = async () => null,
  getSessionId: SessionIdProvider = () => null,
): ApiClient {
  const base = baseUrl.replace(/\/+$/, "");

  async function call<T>(
    method: Method,
    path: string,
    body?: unknown,
    opts: { auth?: boolean; degraded?: boolean } = {},
  ): Promise<T> {
    const headers: Record<string, string> = { Accept: "application/json", "X-Request-ID": requestId() };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const sessionId = getSessionId();
    if (sessionId && /^[\w-]{1,64}$/.test(sessionId)) headers["X-Session-ID"] = sessionId;
    const token = await getToken().catch(() => null);
    if (token) headers.Authorization = `Bearer ${token}`;
    else if (opts.auth) throw new ApiError(401, "unauthenticated", "Sign in to do this");
    let res: Response;
    try {
      res = await fetch(`${base}${path}`, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        keepalive: path === "/api/events",
      });
    } catch {
      throw new ApiError(0, "offline", "You seem to be offline. Check your connection and try again.");
    }
    if (res.status === 204) return undefined as T;
    const text = await res.text();
    let parsed: unknown = null;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = null;
      }
    }
    // a degraded /api/health answers 503 with the same body
    if (!res.ok && !(opts.degraded && res.status === 503 && parsed)) throw errorOf(res.status, parsed);
    return parsed as T;
  }

  const id = (v: string | number) => encodeURIComponent(String(v));
  return {
    health: () => call("GET", "/api/health", undefined, { degraded: true }),
    config: () => call("GET", "/api/config"),
    moods: () => call("GET", "/api/moods"),
    services: () => call("GET", "/api/providers"),
    posters: () => call("GET", "/api/landing/posters"),
    recommendations: (body) => call("POST", "/api/recommendations", body),
    match: (body) => call("POST", "/api/match", body),
    movie: (v, body) => call("POST", `/api/movies/${id(v)}`, body),
    similar: (v, body) => call("POST", `/api/movies/${id(v)}/similar`, body),
    share: (body) => call("POST", "/api/share", body),
    event: (body) => call("POST", "/api/events", body),
    me: () => call("GET", "/api/me", undefined, { auth: true }),
    updateMe: (body) => call("PUT", "/api/me", body, { auth: true }),
    deleteMe: () => call("DELETE", "/api/me", undefined, { auth: true }),
    resetTaste: () => call("DELETE", "/api/me/taste", undefined, { auth: true }),
    saved: () => call("GET", "/api/saved", undefined, { auth: true }),
    save: (movieId) => call("POST", "/api/saved", { movie_id: movieId }, { auth: true }),
    unsave: (movieId) => call("DELETE", `/api/saved/${movieId}`, undefined, { auth: true }),
    history: () => call("GET", "/api/history", undefined, { auth: true }),
    addMatch: (body) => call("POST", "/api/matches", body, { auth: true }),
    swipes: (body) => call("POST", "/api/swipes", body, { auth: true }),
    clearTonight: () => call("DELETE", "/api/swipes/tonight", undefined, { auth: true }),
    seen: (movieId, rating) => call("POST", "/api/seen", { movie_id: movieId, rating }, { auth: true }),
  };
}
