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

  it("requires auth for v2 and serves public endpoints in the v2 shapes", () => {
    const s = createState();
    const denied = handle(s, "GET", "/v2/me", undefined);
    expect(denied.status).toBe(401);
    expect(denied.body.error.code).toBe("unauthenticated");
    expect(handle(s, "GET", "/v2/health").body.status).toBe("ok");
    expect(handle(s, "GET", "/v2/moods").body.moods).toHaveLength(10);
    expect(handle(s, "GET", "/v2/moods").body.moods[0].target).toBeUndefined();
    const id = handle(s, "POST", "/v2/sessions", A, { mood: "cozy" }).body.cards[0].movie_id;
    expect(handle(s, "GET", `/v2/movies/${id}`).body.dna.energy).toBeTypeOf("number");
    expect(handle(s, "GET", "/v2/movies/999999").status).toBe(404);
    expect(handle(s, "GET", "/nope").status).toBe(404);
  });

  it("changes the deck after 5 likes, records likes and replays swipes", () => {
    const s = createState();
    const created = handle(s, "POST", "/v2/sessions", A, { mood: "beast_mode" });
    expect(created.status).toBe(201);
    const sess = created.body;
    expect(sess.cards[0].dna).toBeUndefined();
    const initial = sess.cards.map((c: { movie_id: number }) => c.movie_id);
    let next = sess.cards;
    for (let i = 0; i < 5; i++)
      next = handle(s, "POST", `/v2/sessions/${sess.session_id}/swipes`, A, {
        movie_id: next[0].movie_id,
        action: "like",
      }).body.cards;
    expect(next.map((c: { movie_id: number }) => c.movie_id).slice(0, 5)).not.toEqual(initial.slice(5, 10));
    const swipes = `/v2/sessions/${sess.session_id}/swipes`;
    expect(handle(s, "POST", swipes, A, { movie_id: initial[0], action: "like" }).body.swipe.replayed).toBe(
      true,
    );
    expect(handle(s, "POST", swipes, A, { movie_id: initial[0], action: "skip" }).status).toBe(409);
    expect(handle(s, "POST", swipes, A, { movie_id: initial[0], action: "maybe" }).status).toBe(422);
    expect(handle(s, "GET", `/v2/sessions/${sess.session_id}/cards`, A).body.cards.length).toBeGreaterThan(0);
    expect(handle(s, "GET", `/v2/sessions/${sess.session_id}/cards`, "Bearer dev:eve").status).toBe(404);
    const likes = handle(s, "GET", "/v2/me/likes", A).body;
    expect(likes.items).toHaveLength(5);
    expect(likes.next_page_token).toBeNull();
    const me = handle(s, "GET", "/v2/me", A).body;
    expect(me.profile.dna).not.toBeNull();
    expect(me.stats).toMatchObject({ sessions: 1, swipes: 5, likes: 5 });
    expect(handle(s, "POST", "/v2/sessions", A, { mood: "nope" }).status).toBe(422);
    expect(handle(s, "DELETE", "/v2/me", A)).toEqual({ status: 204, body: undefined });
    expect(handle(s, "GET", "/v2/me", A).body.profile.n_likes).toBe(0);
  });

  it("computes room results with member matches and fairness", () => {
    const s = createState();
    const created = handle(s, "POST", "/v2/rooms", A, { mood: "cozy" });
    expect(created.status).toBe(201);
    const room = created.body;
    const joined = handle(s, "POST", `/v2/rooms/${room.code.toLowerCase()}/join`, "Bearer dev:bob", {}).body;
    expect(joined.members).toHaveLength(2);
    expect(joined.members[1]).toMatchObject({ member: 2, is_you: true });
    expect(handle(s, "POST", `/v2/rooms/${room.code}/join`, "Bearer dev:bob", {}).body.members).toHaveLength(
      2,
    );
    expect(handle(s, "GET", `/v2/rooms/${room.code}/results`, "Bearer dev:eve").status).toBe(403);
    const swiped = handle(s, "POST", `/v2/rooms/${room.code}/swipes`, "Bearer dev:bob", {
      movie_id: joined.cards[0].movie_id,
      action: "love",
    }).body;
    expect(swiped.swipe.action).toBe("love");
    expect(swiped.cards.map((c: { movie_id: number }) => c.movie_id)).not.toContain(joined.cards[0].movie_id);
    const res = handle(s, "GET", `/v2/rooms/${room.code}/results`, A).body;
    expect(res.members).toHaveLength(2);
    expect(res.results[0].members.map((m: { member: number }) => m.member)).toEqual([1, 2]);
    expect(res.results[0].everyone_liked).toBe(false);
    expect(res.match_found).toBe(false);
    expect(handle(s, "POST", "/v2/rooms/NOPE/join", A, {}).status).toBe(404);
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
    expect(fairness([0.9, 0.3])).toBeCloseTo(0.5);
    expect(fairness({})).toBe(0);
  });
});
