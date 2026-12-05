import { describe, expect, it, vi } from "vitest";
import { ApiError, createApiClient } from "@/api/client";

function response(status: number, body: unknown) {
  return new Response(body === undefined ? null : typeof body === "string" ? body : JSON.stringify(body), {
    status,
  });
}

describe("createApiClient", () => {
  it("attaches the ID token, request ID and JSON body", async () => {
    const fetchImpl = vi.fn(async () => response(200, { session_id: "s" }));
    const api = createApiClient("http://api", async () => "tok", fetchImpl);
    await api.createSession({
      mood: "cozy",
      current_mood: null,
      filters: { languages: [], exclude_genres: [] },
      k: 10,
    });
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    const headers = init.headers as Record<string, string>;
    expect(url).toBe("http://api/v2/sessions");
    expect(init.method).toBe("POST");
    expect(headers.Authorization).toBe("Bearer tok");
    expect(headers["X-Request-ID"]).toBeTruthy();
    expect(JSON.parse(init.body as string).mood).toBe("cozy");
  });

  it("calls public endpoints without a token", async () => {
    const getToken = vi.fn(async () => null);
    const fetchImpl = vi.fn(async () => response(200, { moods: [] }));
    const api = createApiClient("http://api", getToken, fetchImpl);
    await api.moods();
    await api.health();
    await api.movie(5);
    expect(getToken).not.toHaveBeenCalled();
    const urls = fetchImpl.mock.calls.map((c) => (c as unknown as [string])[0]);
    expect(urls).toEqual(["http://api/v2/moods", "http://api/v2/health", "http://api/v2/movies/5"]);
  });

  it("maps every endpoint to its path and method", async () => {
    const fetchImpl = vi.fn(async () => response(200, {}));
    const api = createApiClient("http://api", async () => "t", fetchImpl);
    await api.sessionCards("a b");
    await api.swipe("s", 3, "love");
    await api.me();
    await api.deleteMe();
    await api.likes();
    await api.likes("next page");
    await api.createRoom({
      mood: "cozy",
      current_mood: null,
      filters: { languages: [], exclude_genres: [] },
    });
    await api.joinRoom("ABCD");
    await api.roomSwipe("ABCD", 4, "skip");
    await api.roomResults("ABCD");
    const calls = fetchImpl.mock.calls.map((c) => {
      const [u, i] = c as unknown as [string, RequestInit];
      return `${i.method} ${u.replace("http://api", "")}`;
    });
    expect(calls).toEqual([
      "GET /v2/sessions/a%20b/cards",
      "POST /v2/sessions/s/swipes",
      "GET /v2/me",
      "DELETE /v2/me",
      "GET /v2/me/likes",
      "GET /v2/me/likes?page_token=next%20page",
      "POST /v2/rooms",
      "POST /v2/rooms/ABCD/join",
      "POST /v2/rooms/ABCD/swipes",
      "GET /v2/rooms/ABCD/results",
    ]);
  });

  it("throws ApiError with the v2 error message", async () => {
    const api = createApiClient(
      "http://api",
      async () => "t",
      vi.fn(async () => response(404, { error: { code: "not_found", message: "no room with that code" } })),
    );
    await expect(api.joinRoom("NOPE")).rejects.toMatchObject({
      status: 404,
      message: "no room with that code",
    });
  });

  it("throws ApiError with a FastAPI detail message", async () => {
    const api = createApiClient(
      "http://api",
      async () => "t",
      vi.fn(async () => response(422, { detail: "unknown mood" })),
    );
    await expect(api.me()).rejects.toMatchObject({ status: 422, message: "unknown mood" });
  });

  it("uses the first validation message of a 422 list", async () => {
    const api = createApiClient(
      "http://api",
      async () => "t",
      vi.fn(async () => response(422, { detail: [{ msg: "field required" }] })),
    );
    await expect(api.me()).rejects.toThrow("field required");
  });

  it("falls back to a generic message for non-JSON errors", async () => {
    const api = createApiClient(
      "http://api",
      async () => "t",
      vi.fn(async () => response(502, "<html>bad gateway</html>")),
    );
    await expect(api.me()).rejects.toThrow("Request failed (502).");
  });

  it("asks to sign in again when there is no token", async () => {
    const fetchImpl = vi.fn();
    const api = createApiClient("http://api", async () => null, fetchImpl);
    await expect(api.me()).rejects.toBeInstanceOf(ApiError);
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("reports network failures", async () => {
    const api = createApiClient(
      "http://api",
      async () => "t",
      vi.fn(async () => Promise.reject(new TypeError("offline"))),
    );
    await expect(api.me()).rejects.toMatchObject({ status: 0 });
  });

  it("returns undefined for empty bodies and uses the global fetch by default", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValue(response(204, undefined));
    const api = createApiClient("http://api", async () => "t");
    await expect(api.deleteMe()).resolves.toBeUndefined();
    spy.mockRestore();
  });
});
