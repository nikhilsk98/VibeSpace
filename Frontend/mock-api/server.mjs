// In-memory mock of the VibeSpace API (v1 /moods + /health and the v2 draft of contract C4) for local
// development and E2E tests. Accepts Firebase Auth emulator ID tokens (unsigned JWTs) or "dev:<uid>" tokens.
// Usage: node mock-api/server.mjs [port]   (default 8787; MOCK_API_PORT also works)
import { createServer } from "node:http";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { buildCatalog } from "./catalog.mjs";
import {
  fairness,
  meanVector,
  moodTarget,
  recommend,
  toCard,
  updateVector,
  weightedDistance,
} from "./engine.mjs";

const moods = JSON.parse(readFileSync(new URL("./moods.json", import.meta.url), "utf8"));
const catalog = buildCatalog();
const byId = new Map(catalog.map((m) => [m.movie_id, m]));
const VERSIONS = { movie_dna: "mock-movie-dna", retriever: "dna", ranker: "score" };

export function createState() {
  return { users: new Map(), sessions: new Map(), rooms: new Map(), codes: new Map() };
}

function user(state, auth) {
  if (!state.users.has(auth.uid)) {
    state.users.set(auth.uid, {
      uid: auth.uid,
      display_name: auth.name ?? null,
      email: auth.email ?? null,
      likes: [],
      n_sessions: 0,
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

const err = (status, detail) => ({ status, body: { detail } });
const ok = (body) => ({ status: 200, body });

function code() {
  const chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  return Array.from({ length: 6 }, () => chars[Math.floor(Math.random() * chars.length)]).join("");
}

function sessionCards(s) {
  return recommend({
    catalog,
    target: s.vector,
    weights: s.weights,
    filters: s.filters,
    seen: s.seen,
    k: s.k,
  });
}

function swipeInto(s, movie, action) {
  s.seen.add(movie.movie_id);
  s.vector = updateVector(s.vector, movie.dna, action);
  s.n_swipes += 1;
}

function roomView(room, state) {
  return {
    room_id: room.room_id,
    code: room.code,
    mood: room.mood,
    host_uid: room.host_uid,
    status: "open",
    members: [...room.members.values()].map((m) => ({
      uid: m.uid,
      display_name: state.users.get(m.uid)?.display_name ?? null,
      n_swipes: m.n_swipes,
    })),
  };
}

function roomResults(room) {
  const members = [...room.members.values()];
  const liked = new Set(members.flatMap((m) => m.liked));
  const candidates = liked.size ? [...liked].map((id) => byId.get(id)) : [];
  const results = candidates.map((movie) => {
    const matches = Object.fromEntries(
      members.map((m) => [
        m.uid,
        Number((1 - weightedDistance(movie.dna, m.vector, room.weights)).toFixed(4)),
      ]),
    );
    return {
      movie: toCard(movie, room.target, room.weights),
      member_matches: matches,
      fairness: Number(fairness(matches).toFixed(4)),
    };
  });
  results.sort((a, b) => b.fairness - a.fairness);
  return { room_id: room.room_id, results: results.slice(0, 10), n_members: members.length };
}

/** Route one request; pure function of (state, method, path, auth, body) for unit tests. */
export function handle(state, method, path, authHeader, body) {
  if (method === "GET" && path === "/health")
    return ok({ status: "ok", model_version: VERSIONS.movie_dna, catalog_size: catalog.length });
  if (method === "GET" && path === "/moods")
    return ok({
      version: moods.version,
      moods: moods.moods.map(({ target: _t, weights: _w, ...m }) => m),
      current_moods: moods.current_moods,
    });
  let m;
  if (method === "GET" && (m = /^\/v2\/movies\/(\d+)$/.exec(path))) {
    const movie = byId.get(Number(m[1]));
    return movie ? ok(toCard(movie, movie.dna, {})) : err(404, "movie not found");
  }
  if (!path.startsWith("/v2/")) return err(404, "not found");
  const auth = parseAuth(authHeader);
  if (!auth) return err(401, "missing or invalid ID token");
  const u = user(state, auth);

  if (method === "POST" && path === "/v2/sessions") {
    const t = moodTarget(moods, body?.mood, body?.current_mood);
    if (!t) return err(422, `unknown mood '${body?.mood}'`);
    const id = randomUUID();
    const s = {
      id,
      uid: u.uid,
      mood: body.mood,
      current_mood: body.current_mood ?? null,
      vector: { ...t.target },
      weights: t.weights,
      filters: body.filters ?? {},
      seen: new Set(),
      n_swipes: 0,
      k: body.k ?? 10,
    };
    state.sessions.set(id, s);
    u.n_sessions += 1;
    return ok({
      session_id: id,
      mood: s.mood,
      current_mood: s.current_mood,
      cards: sessionCards(s),
      session_dna: s.vector,
      n_swipes: 0,
      model_versions: VERSIONS,
    });
  }
  if ((m = /^\/v2\/sessions\/([^/]+)\/(cards|swipes)$/.exec(path))) {
    const s = state.sessions.get(m[1]);
    if (!s || s.uid !== u.uid) return err(404, "session not found");
    if (method === "GET" && m[2] === "cards") return ok({ cards: sessionCards(s) });
    if (method === "POST" && m[2] === "swipes") {
      const movie = byId.get(body?.movie_id);
      if (!movie || !["like", "love", "skip"].includes(body?.action)) return err(422, "invalid swipe");
      swipeInto(s, movie, body.action);
      if (body.action !== "skip")
        u.likes = [
          ...u.likes.filter((l) => l.movie_id !== movie.movie_id),
          { movie_id: movie.movie_id, action: body.action, liked_at: new Date().toISOString() },
        ];
      return ok({
        session_id: s.id,
        next_cards: sessionCards(s),
        session_dna: s.vector,
        n_swipes: s.n_swipes,
      });
    }
  }
  if (method === "GET" && path === "/v2/me") {
    const profile = meanVector(u.likes.map((l) => byId.get(l.movie_id).dna));
    return ok({
      uid: u.uid,
      display_name: u.display_name,
      email: u.email,
      n_likes: u.likes.length,
      n_sessions: u.n_sessions,
      profile_dna: profile,
    });
  }
  if (method === "DELETE" && path === "/v2/me") {
    state.users.delete(u.uid);
    for (const [id, s] of state.sessions) if (s.uid === u.uid) state.sessions.delete(id);
    for (const room of state.rooms.values()) room.members.delete(u.uid);
    return ok({ deleted: true });
  }
  if (method === "GET" && path === "/v2/me/likes") {
    const likes = [...u.likes].reverse().map((l) => {
      const movie = byId.get(l.movie_id);
      return {
        movie_id: movie.movie_id,
        title: movie.title,
        year: movie.year,
        genres: movie.genres,
        poster_url: movie.poster_url,
        action: l.action,
        liked_at: l.liked_at,
        dna: movie.dna,
      };
    });
    return ok({ likes });
  }
  if (method === "POST" && path === "/v2/rooms") {
    const t = moodTarget(moods, body?.mood, body?.current_mood);
    if (!t) return err(422, `unknown mood '${body?.mood}'`);
    const room = {
      room_id: randomUUID(),
      code: code(),
      mood: body.mood,
      host_uid: u.uid,
      target: t.target,
      weights: t.weights,
      filters: body.filters ?? {},
      members: new Map(),
    };
    room.members.set(u.uid, { uid: u.uid, vector: { ...t.target }, seen: new Set(), liked: [], n_swipes: 0 });
    state.rooms.set(room.room_id, room);
    state.codes.set(room.code, room.room_id);
    return ok(roomView(room, state));
  }
  if (method === "POST" && path === "/v2/rooms/join") {
    const room = state.rooms.get(state.codes.get(String(body?.code ?? "").toUpperCase()));
    if (!room) return err(404, "no room with that code");
    if (!room.members.has(u.uid))
      room.members.set(u.uid, {
        uid: u.uid,
        vector: { ...room.target },
        seen: new Set(),
        liked: [],
        n_swipes: 0,
      });
    return ok(roomView(room, state));
  }
  if ((m = /^\/v2\/rooms\/([^/]+)(?:\/(cards|swipes|results))?$/.exec(path))) {
    const room = state.rooms.get(m[1]);
    if (!room) return err(404, "room not found");
    const member = room.members.get(u.uid);
    if (!member) return err(403, "join the room first");
    const cards = () =>
      recommend({
        catalog,
        target: member.vector,
        weights: room.weights,
        filters: room.filters,
        seen: member.seen,
        k: 10,
      });
    if (method === "GET" && !m[2]) return ok(roomView(room, state));
    if (method === "GET" && m[2] === "cards") return ok({ cards: cards() });
    if (method === "GET" && m[2] === "results") return ok(roomResults(room));
    if (method === "POST" && m[2] === "swipes") {
      const movie = byId.get(body?.movie_id);
      if (!movie || !["like", "love", "skip"].includes(body?.action)) return err(422, "invalid swipe");
      swipeInto(member, movie, body.action);
      if (body.action !== "skip") member.liked.push(movie.movie_id);
      return ok({
        session_id: room.room_id,
        next_cards: cards(),
        session_dna: member.vector,
        n_swipes: member.n_swipes,
      });
    }
  }
  return err(404, "not found");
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
          .end(JSON.stringify({ detail: "invalid JSON" }));
        return;
      }
      const url = new URL(req.url ?? "/", "http://localhost");
      const out = handle(state, req.method ?? "GET", url.pathname, req.headers.authorization, body);
      res.writeHead(out.status, {
        "Content-Type": "application/json",
        "X-Request-ID": req.headers["x-request-id"] ?? randomUUID(),
      });
      res.end(JSON.stringify(out.body));
    });
  });
  server.listen(port, "127.0.0.1", () => console.log(`mock API on http://127.0.0.1:${port}`));
  return server;
}

if (import.meta.url === `file://${process.argv[1]}`) start();
