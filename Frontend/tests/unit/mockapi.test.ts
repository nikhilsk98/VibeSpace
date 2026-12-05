// @vitest-environment node
// The mock API is part of the E2E stack, so its behaviour (session update, fairness, auth) is tested too.
import { describe, expect, it } from "vitest";
// @ts-expect-error plain ESM module without types
import { createState, handle, parseAuth } from "../../mock-api/server.mjs";
// @ts-expect-error plain ESM module without types
import { fairness, updateVector } from "../../mock-api/engine.mjs";

const A = "Bearer dev:alice";

describe("mock API", () => {
  it("parses dev and emulator tokens", () => {
    expect(parseAuth("Bearer dev:bob").uid).toBe("bob");
    const payload = Buffer.from(JSON.stringify({ user_id: "u9", name: "N" })).toString("base64url");
    expect(parseAuth(`Bearer h.${payload}.`).uid).toBe("u9");
    expect(parseAuth("Bearer garbage")).toBeNull();
    expect(parseAuth(undefined)).toBeNull();
  });

  it("requires auth for v2 and serves public endpoints", () => {
    const s = createState();
    expect(handle(s, "GET", "/v2/me", undefined).status).toBe(401);
    expect(handle(s, "GET", "/health").body.status).toBe("ok");
    expect(handle(s, "GET", "/moods").body.moods).toHaveLength(10);
    expect(handle(s, "GET", "/moods").body.moods[0].target).toBeUndefined();
  });

  it("changes the deck after 5 likes and records likes", () => {
    const s = createState();
    const sess = handle(s, "POST", "/v2/sessions", A, { mood: "beast_mode" }).body;
    const initial = sess.cards.map((c: { movie_id: number }) => c.movie_id);
    let next = sess.cards;
    for (let i = 0; i < 5; i++)
      next = handle(s, "POST", `/v2/sessions/${sess.session_id}/swipes`, A, {
        movie_id: next[0].movie_id,
        action: "like",
      }).body.next_cards;
    expect(next.map((c: { movie_id: number }) => c.movie_id).slice(0, 5)).not.toEqual(initial.slice(5, 10));
    expect(handle(s, "GET", "/v2/me/likes", A).body.likes).toHaveLength(5);
    expect(handle(s, "GET", "/v2/me", A).body.profile_dna).not.toBeNull();
    expect(handle(s, "POST", "/v2/sessions", A, { mood: "nope" }).status).toBe(422);
    expect(handle(s, "DELETE", "/v2/me", A).body.deleted).toBe(true);
    expect(handle(s, "GET", "/v2/me", A).body.n_likes).toBe(0);
  });

  it("computes room results with member matches and fairness", () => {
    const s = createState();
    const room = handle(s, "POST", "/v2/rooms", A, { mood: "cozy" }).body;
    expect(
      handle(s, "POST", "/v2/rooms/join", "Bearer dev:bob", { code: room.code.toLowerCase() }).body.members,
    ).toHaveLength(2);
    expect(handle(s, "GET", `/v2/rooms/${room.room_id}`, "Bearer dev:eve").status).toBe(403);
    const cards = handle(s, "GET", `/v2/rooms/${room.room_id}/cards`, "Bearer dev:bob").body.cards;
    handle(s, "POST", `/v2/rooms/${room.room_id}/swipes`, "Bearer dev:bob", {
      movie_id: cards[0].movie_id,
      action: "love",
    });
    const res = handle(s, "GET", `/v2/rooms/${room.room_id}/results`, A).body;
    expect(res.n_members).toBe(2);
    expect(Object.keys(res.results[0].member_matches)).toEqual(["alice", "bob"]);
    expect(handle(s, "POST", "/v2/rooms/join", A, { code: "NOPE" }).status).toBe(404);
  });

  it("follows the session and fairness formulas", () => {
    const zero = Object.fromEntries(
      [
        "energy",
        "intensity",
        "pace",
        "humor",
        "darkness",
        "hopefulness",
        "emotional_intensity",
        "romance",
        "suspense",
        "complexity",
        "realism",
        "inspiration",
      ].map((d) => [d, 0.5]),
    );
    const one = Object.fromEntries(Object.keys(zero).map((d) => [d, 1]));
    expect(updateVector(zero, one, "like").energy).toBeCloseTo(0.65);
    expect(updateVector(zero, one, "love").energy).toBeCloseTo(0.75);
    expect(updateVector(zero, one, "skip").energy).toBeCloseTo(0.425);
    expect(fairness({ a: 0.9, b: 0.3 })).toBeCloseTo(0.6 - 0.1);
    expect(fairness({})).toBe(0);
  });
});
