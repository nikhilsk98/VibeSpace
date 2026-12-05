// In-memory mock of VibeSpace API v2 (contract C4, Deployment/openapi.json) for local development and E2E
// tests: same paths, status codes, response shapes and error body as the real backend. Accepts Firebase Auth emulator ID tokens (unsigned JWTs) or "dev:<uid>" tokens.
// Usage: node mock-api/server.mjs [port]   (default 8787; MOCK_API_PORT also works)
import { createServer } from "node:http";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { buildCatalog } from "./catalog.mjs";
import { fairness, meanVector, moodTarget, recommend, updateVector, weightedDistance } from "./engine.mjs";

const moods = JSON.parse(readFileSync(new URL("./moods.json", import.meta.url), "utf8"));
const catalog = buildCatalog();
const byId = new Map(catalog.map((m) => [m.movie_id, m]));
const CATALOG_VERSION = "mock-catalog";
const ACTIONS = ["like", "love", "skip"];

export function createState() {
  return { users: new Map(), sessions: new Map(), rooms: new Map() };
}

function user(state, auth) {
  if (!state.users.has(auth.uid)) {
    state.users.set(auth.uid, {
      uid: auth.uid,
      user_id: randomUUID(),
      display_name: auth.name ?? null,
      created_at: new Date().toISOString(),
      likes: [],
      swipes: { like: 0, love: 0, skip: 0 },
      n_sessions: 0,
      n_rooms: 0,
    });
  }
  return state.users.get(auth.uid);
}

/** uid / name / email from `Authorization: Bearer <token>`, or null. */
export function parseAuth(header) {
  const m = /^Bearer\s+(.+)$/i.exec(header ?? "");
  if (!m) return null;
  const token = m[1].trim();
  if (token.startsWith("dev:")) return { uid: token.slice(4) || "dev", name: null, email: null };
  const parts = token.split(".");
  if (parts.length < 2) return null;
  try {
    const payload = JSON.parse(
      Buffer.from(parts[1].replace(/-/g, "+").replace(/_/g, "/"), "base64").toString("utf8"),
    );
    const uid = payload.user_id ?? payload.sub;
    return uid ? { uid, name: payload.name ?? null, email: payload.email ?? null } : null;
  } catch {
    return null;
  }
}

/** API v2 error shape (`ErrorResponse`): `{error: {code, message}}`. */
const err = (status, code, message) => ({ status, body: { error: { code, message } } });
const ok = (body, status = 200) => ({ status, body });

function newCode() {
  const chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  return Array.from({ length: 6 }, () => chars[Math.floor(Math.random() * chars.length)]).join("");
}

function meta(cards) {
  return {
    retrievers: ["dna_knn"],
    ranker: "score",
    catalog_version: CATALOG_VERSION,
    candidates: cards.length,
    after_filters: cards.length,
    fallbacks: [],
    timings_ms: {},
  };
}

function cardsFor(target, weights, filters, seen, k) {
  return recommend({ catalog, target, weights, filters, seen, k });
}

function filtersOf(body) {
  const f = body?.filters ?? {};
  return {
    languages: f.languages ?? [],
    max_runtime: f.max_runtime ?? null,
    exclude_genres: f.exclude_genres ?? [],
  };
}

/** Record a swipe on `who` (a session or a room member); returns {replayed} or an error response. */
function recordSwipe(who, body) {
  const movie = byId.get(body?.movie_id);
  if (!movie || !ACTIONS.includes(body?.action))
    return { error: err(422, "validation_error", "invalid swipe") };
  const previous = who.actions.get(movie.movie_id);
  if (previous && previous !== body.action)
    return { error: err(409, "conflict", `movie ${movie.movie_id} was already swiped '${previous}' here`) };
  if (previous) return { movie, replayed: true };
  who.actions.set(movie.movie_id, body.action);
  who.seen.add(movie.movie_id);
  who.vector = updateVector(who.vector, movie.dna, body.action);
  return { movie, replayed: false };
}

function profileOf(u) {
  const dna = meanVector(u.likes.map((l) => byId.get(l.movie_id).dna));
  const n = u.likes.length;
  return { dna, n_likes: n, history_weight: Number((n / (n + 5)).toFixed(4)), updated_at: null };
}

function membersOut(room, uid) {
  return [...room.members.values()].map((m, i) => ({
    member: i + 1,
    display_name: m.display_name,
    is_you: m.uid === uid,
    swipes: m.seen.size,
  }));
}

function roomOut(room, uid, k = 10) {
  const member = room.members.get(uid);
  const cards = cardsFor(member.vector, room.weights, room.filters, member.seen, k);
  return {
    code: room.code,
    mood: room.mood,
    current_mood: room.current_mood,
    filters: room.filters,
    status: "open",
    members: membersOut(room, uid),
    cards,
    meta: meta(cards),
  };
}

function roomResults(room, uid) {
  const members = [...room.members.values()];
  const liked = [];
  for (const m of members)
    for (const [id, a] of m.actions) if (a !== "skip" && !liked.includes(id)) liked.push(id);
  const results = liked.map((id) => {
    const movie = byId.get(id);
    const matches = members.map((m) =>
      Number((1 - weightedDistance(movie.dna, m.vector, room.weights)).toFixed(4)),
    );
    const actions = members.map((m) => m.actions.get(id) ?? null);
    return {
      movie_id: id,
      title: movie.title,
      year: movie.year,
      poster_url: movie.poster_url,
      fairness_score: Number(fairness(matches).toFixed(4)),
      mean_match: Number((matches.reduce((a, b) => a + b, 0) / matches.length).toFixed(4)),
      min_match: Math.min(...matches),
      everyone_liked: actions.every((a) => a === "like" || a === "love"),
      members: members.map((m, i) => ({
        member: i + 1,
        display_name: m.display_name,
        is_you: m.uid === uid,
        match: matches[i],
        action: actions[i],
      })),
    };
  });
  results.sort((a, b) => b.everyone_liked - a.everyone_liked || b.fairness_score - a.fairness_score);
  return {
    code: room.code,
    status: "open",
    members: membersOut(room, uid),
    results: results.slice(0, 10),
    match_found: results.some((r) => r.everyone_liked),
  };
}

/** Route one request; pure function of (state, method, path, auth, body) for unit tests. */
export function handle(state, method, path, authHeader, body) {
  if (method === "GET" && (path === "/health" || path === "/v2/health"))
    return ok({
      status: "ok",
      environment: "dev",
      database: { status: "disabled" },
      redis: { status: "disabled" },
      catalog_version: CATALOG_VERSION,
      catalog_size: catalog.length,
      recommendable: catalog.length,
      retriever: ["dna_knn"],
      ranker: "score",
      plugins: { dna_knn: "on", ranker: "score" },
    });
  if (method === "GET" && path === "/v2/moods")
    return ok({
      version: moods.version,
      moods: moods.moods.map(({ target: _t, weights: _w, ...m }) => m),
      current_moods: moods.current_moods,
    });
  let m;
  if (method === "GET" && (m = /^\/v2\/movies\/(\d+)$/.exec(path))) {
    const movie = byId.get(Number(m[1]));
    if (!movie) return err(404, "not_found", "movie not found");
    const { dna, ...rest } = movie;
    return ok({ ...rest, dna, has_dna_labels: true, dna_source: "label", catalog_version: CATALOG_VERSION });
  }
  if (!path.startsWith("/v2/")) return err(404, "not_found", "not found");
  const auth = parseAuth(authHeader);
  if (!auth) return err(401, "unauthenticated", "missing or invalid ID token");
  const u = user(state, auth);

  if (method === "POST" && path === "/v2/sessions") {
    const t = moodTarget(moods, body?.mood, body?.current_mood);
    if (!t) return err(422, "unknown_mood", `unknown mood '${body?.mood}'`);
    const s = {
      id: randomUUID(),
      uid: u.uid,
      mood: body.mood,
      current_mood: body.current_mood ?? null,
      target: t.target,
      vector: { ...t.target },
      weights: t.weights,
      filters: filtersOf(body),
      seen: new Set(),
      actions: new Map(),
      k: body.k ?? 10,
      started_at: new Date().toISOString(),
    };
    state.sessions.set(s.id, s);
    u.n_sessions += 1;
    const cards = cardsFor(s.vector, s.weights, s.filters, s.seen, s.k);
    return ok(
      {
        session_id: s.id,
        cards,
        meta: meta(cards),
        mood: s.mood,
        current_mood: s.current_mood,
        filters: s.filters,
        target_dna: s.target,
        started_at: s.started_at,
      },
      201,
    );
  }
  if ((m = /^\/v2\/sessions\/([^/]+)\/(cards|swipes)$/.exec(path))) {
    const s = state.sessions.get(m[1]);
    if (!s || s.uid !== u.uid) return err(404, "not_found", "session not found");
    if (method === "GET" && m[2] === "cards") {
      const cards = cardsFor(s.vector, s.weights, s.filters, s.seen, s.k);
      return ok({ session_id: s.id, cards, meta: meta(cards) });
    }
    if (method === "POST" && m[2] === "swipes") {
      const r = recordSwipe(s, body);
      if (r.error) return r.error;
      if (!r.replayed) {
        u.swipes[body.action] += 1;
        if (body.action !== "skip")
          u.likes = [
            ...u.likes.filter((l) => l.movie_id !== r.movie.movie_id),
            { movie_id: r.movie.movie_id, action: body.action, liked_at: new Date().toISOString() },
          ];
      }
      const cards = cardsFor(s.vector, s.weights, s.filters, s.seen, s.k);
      return ok({
        session_id: s.id,
        cards,
        meta: meta(cards),
        swipe: {
          movie_id: r.movie.movie_id,
          action: body.action,
          replayed: r.replayed,
          session_dna: s.vector,
          profile_likes: u.likes.length,
        },
      });
    }
  }
  if (method === "GET" && path === "/v2/me")
    return ok({
      user_id: u.user_id,
      display_name: u.display_name,
      created_at: u.created_at,
      profile: profileOf(u),
      stats: {
        sessions: u.n_sessions,
        swipes: u.swipes.like + u.swipes.love + u.swipes.skip,
        likes: u.swipes.like,
        loves: u.swipes.love,
        skips: u.swipes.skip,
        rooms: u.n_rooms,
      },
    });
  if (method === "DELETE" && path === "/v2/me") {
    state.users.delete(u.uid);
    for (const [id, s] of state.sessions) if (s.uid === u.uid) state.sessions.delete(id);
    for (const room of state.rooms.values()) room.members.delete(u.uid);
    return { status: 204, body: undefined };
  }
  if (method === "GET" && path === "/v2/me/likes") {
    const items = [...u.likes].reverse().map((l) => {
      const movie = byId.get(l.movie_id);
      return {
        movie_id: movie.movie_id,
        action: l.action,
        liked_at: l.liked_at,
        title: movie.title,
        year: movie.year,
        genres: movie.genres,
        poster_url: movie.poster_url,
      };
    });
    return ok({ items, next_page_token: null });
  }
  if (method === "POST" && path === "/v2/rooms") {
    const t = moodTarget(moods, body?.mood, body?.current_mood);
    if (!t) return err(422, "unknown_mood", `unknown mood '${body?.mood}'`);
    const room = {
      code: newCode(),
      mood: body.mood,
      current_mood: body.current_mood ?? null,
      target: t.target,
      weights: t.weights,
      filters: filtersOf(body),
      members: new Map(),
    };
    room.members.set(u.uid, member(u, t.target));
    state.rooms.set(room.code, room);
    u.n_rooms += 1;
    return ok(roomOut(room, u.uid, body.k ?? 10), 201);
  }
  if ((m = /^\/v2\/rooms\/([^/]+)\/(join|swipes|results)$/.exec(path))) {
    const room = state.rooms.get(m[1].toUpperCase());
    if (!room) return err(404, "not_found", "no room with that code");
    if (method === "POST" && m[2] === "join") {
      if (!room.members.has(u.uid)) {
        room.members.set(u.uid, member(u, room.target));
        u.n_rooms += 1;
      }
      return ok(roomOut(room, u.uid, body?.k ?? 10));
    }
    const me = room.members.get(u.uid);
    if (!me) return err(403, "forbidden", "join the room first (POST /v2/rooms/{code}/join)");
    if (method === "GET" && m[2] === "results") return ok(roomResults(room, u.uid));
    if (method === "POST" && m[2] === "swipes") {
      const r = recordSwipe(me, body);
      if (r.error) return r.error;
      return ok({
        ...roomOut(room, u.uid, body.k ?? 10),
        swipe: {
          movie_id: r.movie.movie_id,
          action: body.action,
          replayed: r.replayed,
          session_dna: me.vector,
          profile_likes: 0,
        },
      });
    }
  }
  return err(404, "not_found", "not found");
}

function member(u, target) {
  return {
    uid: u.uid,
    display_name: u.display_name,
    vector: { ...target },
    seen: new Set(),
    actions: new Map(),
  };
}

export function start(port = Number(process.env.MOCK_API_PORT ?? process.argv[2] ?? 8787)) {
  const state = createState();
  const server = createServer((req, res) => {
    const origin = req.headers.origin ?? "*";
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Vary", "Origin");
    res.setHeader("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Request-ID");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    if (req.method === "OPTIONS") {
      res.writeHead(204).end();
      return;
    }
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      let body;
      try {
        body = raw ? JSON.parse(raw) : undefined;
      } catch {
        res
          .writeHead(422, { "Content-Type": "application/json" })
          .end(JSON.stringify({ error: { code: "validation_error", message: "invalid JSON" } }));
        return;
      }
      const url = new URL(req.url ?? "/", "http://localhost");
      const out = handle(state, req.method ?? "GET", url.pathname, req.headers.authorization, body);
      const requestId = req.headers["x-request-id"] ?? randomUUID();
      if (out.body === undefined) {
        res.writeHead(out.status, { "X-Request-ID": requestId }).end();
        return;
      }
      res.writeHead(out.status, { "Content-Type": "application/json", "X-Request-ID": requestId });
      res.end(JSON.stringify(out.body));
    });
  });
  server.listen(port, "127.0.0.1", () => console.log(`mock API on http://127.0.0.1:${port}`));
  return server;
}

if (import.meta.url === `file://${process.argv[1]}`) start();
