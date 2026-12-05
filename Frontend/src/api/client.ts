/**
 * Thin typed fetch wrapper over VibeSpace API v2 (contract C4, `Deployment/openapi.json`). Every request carries
 * a request ID; authenticated calls attach the Firebase ID token as `Authorization: Bearer <token>`.
 */
import type {
  CardsResponse,
  Health,
  LikesResponse,
  Me,
  MoodsResponse,
  Movie,
  Room,
  RoomCreate,
  RoomResults,
  RoomSwipeResult,
  Session,
  SessionCreate,
  SwipeAction,
  SwipeResult,
} from "./types";

export type TokenProvider = () => Promise<string | null>;
type Method = "GET" | "POST" | "DELETE";

/** An HTTP error with the API's message when it sent one. */
export class ApiError extends Error {
  readonly status: number;
  readonly requestId: string;

  constructor(status: number, message: string, requestId: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.requestId = requestId;
  }
}

function newRequestId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `req-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

/** The message of a v2 error (`{error: {code, message}}`) or of a FastAPI `detail`. */
function detailOf(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "error" in body) {
    const error = (body as { error: unknown }).error;
    if (error && typeof error === "object" && "message" in error) {
      const message = (error as { message: unknown }).message;
      if (typeof message === "string" && message) return message;
    }
  }
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown };
      if (typeof first?.msg === "string") return first.msg;
    }
  }
  return fallback;
}

export interface ApiClient {
  health(): Promise<Health>;
  moods(): Promise<MoodsResponse>;
  createSession(body: SessionCreate): Promise<Session>;
  sessionCards(sessionId: string): Promise<CardsResponse>;
  swipe(sessionId: string, movieId: number, action: SwipeAction): Promise<SwipeResult>;
  me(): Promise<Me>;
  deleteMe(): Promise<void>;
  likes(pageToken?: string | null): Promise<LikesResponse>;
  createRoom(body: RoomCreate): Promise<Room>;
  /** Join a room by its code; idempotent, so it also returns a member's current cards. */
  joinRoom(code: string): Promise<Room>;
  roomSwipe(code: string, movieId: number, action: SwipeAction): Promise<RoomSwipeResult>;
  roomResults(code: string): Promise<RoomResults>;
  movie(movieId: number): Promise<Movie>;
}

/** Create a client for `baseUrl`; `getToken` returns the current ID token (or null when signed out). */
export function createApiClient(
  baseUrl: string,
  getToken: TokenProvider,
  fetchImpl: typeof fetch = (...args) => globalThis.fetch(...args),
): ApiClient {
  async function request<T>(method: Method, path: string, body?: unknown, auth = true): Promise<T> {
    const requestId = newRequestId();
    const headers: Record<string, string> = { Accept: "application/json", "X-Request-ID": requestId };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (auth) {
      const token = await getToken();
      if (!token) throw new ApiError(401, "Please sign in again.", requestId);
      headers.Authorization = `Bearer ${token}`;
    }
    let response: Response;
    try {
      response = await fetchImpl(`${baseUrl}${path}`, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch {
      throw new ApiError(0, "Can't reach VibeSpace. Check your connection and try again.", requestId);
    }
    const text = await response.text();
    let parsed: unknown = undefined;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = undefined;
      }
    }
    if (!response.ok) {
      throw new ApiError(
        response.status,
        detailOf(parsed, `Request failed (${response.status}).`),
        requestId,
      );
    }
    return parsed as T;
  }

  const enc = encodeURIComponent;
  return {
    health: () => request("GET", "/v2/health", undefined, false),
    moods: () => request("GET", "/v2/moods", undefined, false),
    createSession: (body) => request("POST", "/v2/sessions", body),
    sessionCards: (id) => request("GET", `/v2/sessions/${enc(id)}/cards`),
    swipe: (id, movie_id, action) => request("POST", `/v2/sessions/${enc(id)}/swipes`, { movie_id, action }),
    me: () => request("GET", "/v2/me"),
    deleteMe: () => request("DELETE", "/v2/me"),
    likes: (pageToken) => request("GET", `/v2/me/likes${pageToken ? `?page_token=${enc(pageToken)}` : ""}`),
    createRoom: (body) => request("POST", "/v2/rooms", body),
    joinRoom: (code) => request("POST", `/v2/rooms/${enc(code)}/join`, {}),
    roomSwipe: (code, movie_id, action) =>
      request("POST", `/v2/rooms/${enc(code)}/swipes`, { movie_id, action }),
    roomResults: (code) => request("GET", `/v2/rooms/${enc(code)}/results`),
    movie: (id) => request("GET", `/v2/movies/${id}`, undefined, false),
  };
}
