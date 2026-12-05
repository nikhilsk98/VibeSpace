"""Staging helpers for ``deploy_staging.sh`` and the Locust load test (standard library only).

    python deploy/staging.py tcp-url --port 6543 < socket-url        # Cloud SQL socket URL -> proxy TCP URL
    python deploy/staging.py smoke --url https://...run.app          # API v2 smoke flow with a smoke-* test user
    python deploy/staging.py users create --prefix loadtest- --count 50 --file users.json
    python deploy/staging.py users delete --file users.json          # API account + Firebase account of each
    python deploy/staging.py users purge                             # leftover smoke-* / loadtest-* accounts

Test users: Firebase custom tokens for uids starting ``smoke-`` / ``loadtest-`` are signed by the service account
``vibespace-smoke`` (IAM signJwt; no key file exists) and exchanged for ID tokens through the Identity Toolkit API
with the caller's OAuth token (no web API key). The staging API accepts custom-token sign-ins only for those
prefixes (``auth.test_uid_prefixes``), and every helper here deletes the users it creates. Google access tokens come
from ``gcloud auth print-access-token`` (or ``GOOGLE_OAUTH_ACCESS_TOKEN``); nothing secret is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

PROJECT_ID = os.environ.get("PROJECT_ID", "vibespace-mlops")
SIGNER = os.environ.get("SMOKE_SIGNER", f"vibespace-smoke@{PROJECT_ID}.iam.gserviceaccount.com")
IDENTITY_TOOLKIT = "https://identitytoolkit.googleapis.com/v1"
IAM_CREDENTIALS = "https://iamcredentials.googleapis.com/v1"
CUSTOM_TOKEN_AUDIENCE = "https://identitytoolkit.googleapis.com/google.identity.identitytoolkit.v1.IdentityToolkit"  # noqa: S105 - an audience URL
TEST_PREFIXES = ("smoke-", "loadtest-")


class HttpError(RuntimeError):
    """Non-2xx answer (status and a short body excerpt; never a token)."""

    def __init__(self, method: str, url: str, status: int, body: str) -> None:
        safe_url = url.split("?")[0]
        super().__init__(f"{method} {safe_url} -> HTTP {status}: {body[:300]}")
        self.status = status


@dataclass
class Reply:
    """An HTTP answer."""

    status: int
    body: Any
    headers: dict[str, str]
    ms: float


def http(
    method: str,
    url: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    expect: tuple[int, ...] | None = (200,),
) -> Reply:
    """JSON request; raises :class:`HttpError` when the status is not in ``expect`` (None: never)."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)  # noqa: S310 - https URLs built here
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:  # noqa: S310
            status, raw, res_headers = res.status, res.read(), dict(res.headers)
    except urllib.error.HTTPError as err:
        status, raw, res_headers = err.code, err.read(), dict(err.headers or {})
    ms = (time.perf_counter() - start) * 1000
    text = raw.decode("utf-8", "replace")
    try:
        parsed: Any = json.loads(text) if text else None
    except json.JSONDecodeError:
        parsed = text
    if expect is not None and status not in expect:
        raise HttpError(method, url, status, text)
    return Reply(status, parsed, res_headers, ms)


# ---------------------------------------------------------------------------- Cloud SQL URL
def tcp_url(socket_url: str, host: str = "127.0.0.1", port: int = 5432) -> str:
    """``...@/db?host=/cloudsql/<conn>`` (Cloud Run socket form) -> ``...@host:port/db`` (Cloud SQL Auth Proxy)."""
    parts = urllib.parse.urlsplit(socket_url.strip())
    if "@" not in parts.netloc:
        raise ValueError("database URL has no credentials")
    credentials = parts.netloc.rsplit("@", 1)[0]
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k != "host"]
    return urllib.parse.urlunsplit(
        (parts.scheme, f"{credentials}@{host}:{port}", parts.path, urllib.parse.urlencode(query), "")
    )


# ---------------------------------------------------------------------------- Google + Firebase
def _gcloud(*args: str) -> str:
    out = subprocess.run(["gcloud", *args], check=True, capture_output=True, text=True)  # noqa: S603, S607
    return out.stdout.strip()


def access_token() -> str:
    """OAuth access token of the active gcloud account (or ``GOOGLE_OAUTH_ACCESS_TOKEN``)."""
    return os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN") or _gcloud("auth", "print-access-token")


@cache
def _bill_project() -> bool:
    """Name the quota project for user logins; service accounts (CI) bill their own project automatically."""
    flag = os.environ.get("GOOGLE_QUOTA_PROJECT_HEADER")
    if flag is not None:
        return flag == "1"
    return not _gcloud("config", "get-value", "account").endswith(".gserviceaccount.com")


def _google(token: str) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if _bill_project():
        headers["X-Goog-User-Project"] = PROJECT_ID
    return headers


def custom_token(token: str, uid: str, signer: str = SIGNER) -> str:
    """Firebase custom token for ``uid``, signed by ``signer`` through IAM signJwt (no key file)."""
    if not uid.startswith(TEST_PREFIXES):
        raise ValueError(f"test users must start with one of {TEST_PREFIXES}")
    now = int(time.time())
    claims = {"iss": signer, "sub": signer, "aud": CUSTOM_TOKEN_AUDIENCE, "iat": now, "exp": now + 3600, "uid": uid}
    url = f"{IAM_CREDENTIALS}/projects/-/serviceAccounts/{signer}:signJwt"
    return str(http("POST", url, {"payload": json.dumps(claims)}, headers=_google(token)).body["signedJwt"])


@dataclass
class TestUser:
    """A signed-in test user (ID token valid for one hour)."""

    uid: str
    id_token: str

    @property
    def headers(self) -> dict[str, str]:
        """``Authorization`` header for the API."""
        return {"Authorization": f"Bearer {self.id_token}"}


def sign_in(token: str, uid: str, custom: str) -> TestUser:
    """Exchange the custom token of ``uid`` for an ID token (OAuth-authorised: no web API key needed)."""
    url = f"{IDENTITY_TOOLKIT}/accounts:signInWithCustomToken"
    body = http("POST", url, {"token": custom, "returnSecureToken": True}, headers=_google(token)).body
    return TestUser(uid=uid, id_token=str(body["idToken"]))


def create_users(prefix: str, count: int, token: str | None = None) -> list[TestUser]:
    """``count`` new test users ``<prefix><random>-<n>``."""
    token = token or access_token()
    run = secrets.token_hex(3)
    uids = [f"{prefix}{run}-{i:03d}" for i in range(count)]
    return [sign_in(token, uid, custom_token(token, uid)) for uid in uids]


def admin_delete(uids: list[str], headers: dict[str, str]) -> int:
    """Delete Firebase accounts by uid with the admin API (needs ``firebaseauth.users.delete``); returns the count."""
    deleted = 0
    for i in range(0, len(uids), 1000):
        batch = uids[i : i + 1000]
        url = f"{IDENTITY_TOOLKIT}/projects/{PROJECT_ID}/accounts:batchDelete"
        body = http("POST", url, {"localIds": batch, "force": True}, headers=headers).body or {}
        deleted += len(batch) - len(body.get("errors", []))
    return deleted


def delete_users(users: list[TestUser], api_url: str | None = None, token: str | None = None) -> dict[str, int]:
    """Delete each user's API account (``DELETE /v2/me``) and Firebase account; returns counts.

    A user deletes its own Firebase account with its ID token; Firebase refuses that once the sign-in is older
    than about five minutes (a long load test), so those accounts are deleted with the admin API instead.
    """
    headers = _google(token or access_token())
    done = {"api": 0, "firebase": 0, "errors": 0}
    stale: list[str] = []
    for user in users:
        if api_url:
            reply = http("DELETE", f"{api_url}/v2/me", headers=user.headers, expect=None)
            done["api" if reply.status in (204, 401) else "errors"] += 1
        url = f"{IDENTITY_TOOLKIT}/accounts:delete"
        reply = http("POST", url, {"idToken": user.id_token}, headers=headers, expect=None)
        if reply.status == 200:
            done["firebase"] += 1
        else:
            stale.append(user.uid)
    if stale:
        try:
            removed = admin_delete(stale, headers)
        except HttpError as exc:
            print(f"admin delete failed: {exc}", file=sys.stderr)
            removed = 0
        done["firebase"] += removed
        done["errors"] += len(stale) - removed
    return done


def purge_test_users(token: str | None = None, prefixes: tuple[str, ...] = TEST_PREFIXES) -> int:
    """Delete every Firebase account whose uid starts with a test prefix (left over by an interrupted run)."""
    headers = _google(token or access_token())
    url = f"{IDENTITY_TOOLKIT}/projects/{PROJECT_ID}/accounts:query"
    body = http("POST", url, {"returnUserInfo": True, "limit": "500"}, headers=headers).body or {}
    uids = [u["localId"] for u in body.get("userInfo", []) if str(u.get("localId", "")).startswith(prefixes)]
    return admin_delete(uids, headers) if uids else 0


# ---------------------------------------------------------------------------- smoke test
def _check(results: list[dict[str, Any]], name: str, reply: Reply, ok: bool) -> Reply:
    results.append({"check": name, "status": reply.status, "ms": round(reply.ms, 1), "ok": bool(ok)})
    print(f"  {'PASS' if ok else 'FAIL'} {name:<28} HTTP {reply.status} ({reply.ms:.0f} ms)", flush=True)
    return reply


def wait_healthy(url: str, timeout_s: float = 240.0) -> Reply:
    """Poll ``/v2/health`` until it reports ok (a new revision loads the catalog and connects first)."""
    deadline = time.time() + timeout_s
    while True:
        try:
            reply = http("GET", f"{url}/v2/health", expect=None, timeout=60)
        except (urllib.error.URLError, TimeoutError) as exc:
            reply = Reply(0, str(exc), {}, 0.0)
        if reply.status == 200 or time.time() > deadline:
            return reply
        time.sleep(5)


def smoke(url: str) -> dict[str, Any]:
    """Health, public routes and a signed-in session / room flow with a fresh ``smoke-`` user (deleted after)."""
    url = url.rstrip("/")
    results: list[dict[str, Any]] = []
    health = wait_healthy(url)
    body = health.body if isinstance(health.body, dict) else {}
    _check(results, "GET /v2/health", health, health.status == 200 and body.get("status") == "ok")
    print(f"    catalog {body.get('catalog_version')}, retrievers {body.get('retriever')}", flush=True)
    _check(results, "GET /health", h := http("GET", f"{url}/health", expect=None), h.status == 200)
    moods = http("GET", f"{url}/v2/moods", expect=None)
    listed = moods.body.get("moods", []) if isinstance(moods.body, dict) else []
    _check(results, "GET /v2/moods", moods, moods.status == 200 and len(listed) > 0)
    anon = http("POST", f"{url}/v2/sessions", {"mood": "cozy"}, expect=None)
    _check(results, "POST /v2/sessions (no token)", anon, anon.status == 401)

    token = access_token()
    user = create_users("smoke-", 1, token)[0]
    try:
        session = http("POST", f"{url}/v2/sessions", {"mood": "cozy", "k": 5}, user.headers, expect=None)
        cards = session.body.get("cards", []) if session.status == 201 else []
        _check(results, "POST /v2/sessions", session, session.status == 201 and len(cards) == 5)
        if cards:
            sid, movie = session.body["session_id"], cards[0]["movie_id"]
            swipe = http(
                "POST",
                f"{url}/v2/sessions/{sid}/swipes",
                {"movie_id": movie, "action": "love"},
                user.headers,
                expect=None,
            )
            _check(results, "POST /v2/sessions/{id}/swipes", swipe, swipe.status == 200)
            more = http("GET", f"{url}/v2/sessions/{sid}/cards?k=5", headers=user.headers, expect=None)
            ok = more.status == 200 and movie not in [c["movie_id"] for c in more.body.get("cards", [])]
            _check(results, "GET /v2/sessions/{id}/cards", more, ok)
            film = http("GET", f"{url}/v2/movies/{movie}", expect=None)
            _check(results, "GET /v2/movies/{id}", film, film.status == 200)
        me = http("GET", f"{url}/v2/me", headers=user.headers, expect=None)
        _check(results, "GET /v2/me", me, me.status == 200 and me.body.get("stats", {}).get("loves", 0) >= 1)
        likes = http("GET", f"{url}/v2/me/likes", headers=user.headers, expect=None)
        _check(results, "GET /v2/me/likes", likes, likes.status == 200 and len(likes.body.get("items", [])) >= 1)
        room = http("POST", f"{url}/v2/rooms", {"mood": "feel_good"}, user.headers, expect=None)
        _check(results, "POST /v2/rooms", room, room.status == 201)
        if room.status == 201:
            code = room.body["code"]
            res = http("GET", f"{url}/v2/rooms/{code}/results", headers=user.headers, expect=None)
            _check(results, "GET /v2/rooms/{code}/results", res, res.status == 200)
    finally:
        cleanup = delete_users([user], url, token)
        print(f"    test user removed (api {cleanup['api']}, firebase {cleanup['firebase']})", flush=True)
    passed = all(r["ok"] for r in results)
    return {
        "url": url,
        "passed": passed,
        "checks": results,
        "catalog_version": body.get("catalog_version"),
    }


def summary_markdown(record: dict[str, Any] | None, options: str = "") -> str:
    """Job-summary markdown for a ``last_staging_deploy.json`` record (None: no deployment happened)."""
    lines = ["### vibespace-api-staging"]
    if not record:
        lines.append(f"- {options or 'no options'}: no deployment record (dry run, or the deploy did not start)")
        return "\n".join(lines) + "\n"
    smoke = record.get("smoke") or {}
    lines += [
        f"- status: **{record.get('status')}**",
        f"- URL: {record.get('url')}",
        f"- revision: {record.get('revision')}",
        f"- image: `{record.get('image')}`",
        f"- smoke test: v1 {smoke.get('v1')}, v2 {smoke.get('v2')}",
    ]
    for check in smoke.get("v2_checks") or []:
        lines.append(
            f"  - {'pass' if check['ok'] else 'FAIL'} {check['check']} (HTTP {check['status']}, {check['ms']} ms)"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="VibeSpace staging helpers")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tcp-url", help="read a Cloud SQL socket URL on stdin, print the proxy TCP URL")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5432)
    p = sub.add_parser("smoke", help="API v2 smoke test with a smoke-* user")
    p.add_argument("--url", required=True)
    p.add_argument("--out", default=None, help="write the result JSON here")
    p = sub.add_parser("summary", help="markdown summary of a deployment record")
    p.add_argument("--file", required=True)
    p.add_argument("--options", default="")
    p = sub.add_parser("users", help="create or delete load-test users")
    p.add_argument("action", choices=["create", "delete", "purge"])
    p.add_argument("--prefix", default="loadtest-", choices=TEST_PREFIXES)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--file", default=None, help="tokens file (created owner-only; removed by delete)")
    p.add_argument("--api-url", default=None, help="also delete the users' API accounts (DELETE /v2/me)")
    args = parser.parse_args(argv)

    if args.command == "tcp-url":
        print(tcp_url(sys.stdin.read(), args.host, args.port))
        return 0
    if args.command == "summary":
        record_path = Path(args.file)
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
        print(summary_markdown(record, args.options), end="")
        return 0
    if args.command == "smoke":
        result = smoke(args.url)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"API v2 smoke test: {'passed' if result['passed'] else 'FAILED'}")
        return 0 if result["passed"] else 1
    if args.action == "purge":
        print(f"deleted {purge_test_users()} leftover test users ({', '.join(TEST_PREFIXES)})")
        return 0
    if not args.file:
        parser.error("users create / delete need --file")
    path = Path(args.file)
    if args.action == "create":
        users = create_users(args.prefix, args.count)
        path.touch(mode=0o600)
        path.write_text(json.dumps([asdict(u) for u in users]), encoding="utf-8")
        print(f"created {len(users)} test users ({args.prefix}*) -> {path}")
        return 0
    users = [TestUser(**u) for u in json.loads(path.read_text(encoding="utf-8"))]
    counts = delete_users(users, args.api_url.rstrip("/") if args.api_url else None)
    path.unlink()
    print(f"deleted {len(users)} test users: {counts}")
    return 0 if counts["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
