"""deploy/staging.py: database URL rewrite, test-user rules, HTTP errors and the smoke flow on a fake API."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from deploy import staging

FAKE_GOOGLE_TOKEN = "fake-access-token"  # noqa: S105 - test value


def test_tcp_url_rewrites_the_cloud_sql_socket_form() -> None:
    socket_url = "postgresql+asyncpg://vibespace_app:p%40ss@/vibespace?host=/cloudsql/proj:us-east1:vibespace-db"
    assert (
        staging.tcp_url(socket_url, port=6543) == "postgresql+asyncpg://vibespace_app:p%40ss@127.0.0.1:6543/vibespace"
    )
    keeps = "postgresql://u:p@/db?host=/cloudsql/x&sslmode=disable\n"
    assert staging.tcp_url(keeps, "localhost", 5) == "postgresql://u:p@localhost:5/db?sslmode=disable"
    with pytest.raises(ValueError, match="credentials"):
        staging.tcp_url("postgresql:///db?host=/cloudsql/x")


def test_cli_tcp_url(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("postgresql://u:p@/db?host=/cloudsql/x"))
    assert staging.main(["tcp-url", "--port", "7000"]) == 0
    assert capsys.readouterr().out.strip() == "postgresql://u:p@127.0.0.1:7000/db"


def test_only_test_prefixes_get_custom_tokens() -> None:
    with pytest.raises(ValueError, match="smoke-"):
        staging.custom_token("token", "real-user")


def test_http_error_hides_the_query_string() -> None:
    err = staging.HttpError("POST", "https://x.example/v1/a?key=secret", 403, "denied")
    assert "secret" not in str(err) and "HTTP 403" in str(err) and err.status == 403


def test_quota_header_follows_the_account_type(monkeypatch: pytest.MonkeyPatch) -> None:
    staging._bill_project.cache_clear()
    monkeypatch.setenv("GOOGLE_QUOTA_PROJECT_HEADER", "0")
    assert staging._google("t") == {"Authorization": "Bearer t"}
    staging._bill_project.cache_clear()
    monkeypatch.setenv("GOOGLE_QUOTA_PROJECT_HEADER", "1")
    assert staging._google("t")["X-Goog-User-Project"] == staging.PROJECT_ID
    staging._bill_project.cache_clear()


class _FakeApi(BaseHTTPRequestHandler):
    """Just enough of API v2 for the smoke flow."""

    def log_message(self, *args: Any) -> None:
        """Quiet."""

    def _send(self, status: int, body: Any = None) -> None:
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        signed = self.headers.get("Authorization") == "Bearer id-smoke"
        routes: dict[str, Any] = {
            "/v2/health": {"status": "ok", "catalog_version": "fixture-1"},
            "/health": {"status": "ok"},
            "/v2/moods": {"moods": [{"id": "cozy"}]},
            "/v2/sessions/s1/cards?k=5": {"cards": [{"movie_id": 9}]},
            "/v2/movies/1": {"movie_id": 1},
            "/v2/me": {"stats": {"loves": 1}},
            "/v2/me/likes": {"items": [{"movie_id": 1}]},
            "/v2/rooms/ABC123/results": {"results": []},
        }
        if self.path not in routes or (self.path.startswith(("/v2/me", "/v2/sessions", "/v2/rooms")) and not signed):
            self._send(404 if self.path not in routes else 401, {"error": {}})
            return
        self._send(200, routes[self.path])

    def do_POST(self) -> None:  # noqa: N802
        signed = self.headers.get("Authorization") == "Bearer id-smoke"
        if not signed:
            self._send(401, {"error": {}})
        elif self.path == "/v2/sessions":
            self._send(201, {"session_id": "s1", "cards": [{"movie_id": i} for i in range(1, 6)]})
        elif self.path == "/v2/sessions/s1/swipes":
            self._send(200, {"cards": []})
        elif self.path == "/v2/rooms":
            self._send(201, {"code": "ABC123"})
        else:
            self._send(404, {"error": {}})

    def do_DELETE(self) -> None:  # noqa: N802
        self._send(204)


@pytest.fixture
def fake_api() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeApi)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()


def test_smoke_flow_passes_and_cleans_up(
    fake_api: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(staging, "access_token", lambda: "google-token")
    monkeypatch.setattr(staging, "create_users", lambda prefix, n, token: [staging.TestUser("smoke-x", "id-smoke")])
    monkeypatch.setattr(
        staging,
        "delete_users",
        lambda users, url, token: deleted.extend(u.uid for u in users) or {"api": 1, "firebase": 1},
    )
    out = tmp_path / "smoke.json"
    assert staging.main(["smoke", "--url", fake_api + "/", "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["passed"] and result["catalog_version"] == "fixture-1" and len(result["checks"]) == 12
    assert deleted == ["smoke-x"] and "API v2 smoke test: passed" in capsys.readouterr().out


def test_summary_markdown(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    record = {
        "status": "ok",
        "url": "https://s.example",
        "revision": "r-1",
        "image": "img:1",
        "smoke": {
            "v1": "passed",
            "v2": "passed",
            "v2_checks": [{"check": "GET /v2/me", "ok": True, "status": 200, "ms": 3}],
        },
    }
    text = staging.summary_markdown(record)
    assert "**ok**" in text and "pass GET /v2/me (HTTP 200, 3 ms)" in text
    assert "no deployment record" in staging.summary_markdown(None, "--dry-run")
    assert staging.main(["summary", "--file", str(tmp_path / "missing.json"), "--options=--dry-run"]) == 0
    assert "--dry-run: no deployment record" in capsys.readouterr().out


def test_stale_sign_ins_fall_back_to_the_admin_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Any]] = []

    def fake_http(method: str, url: str, body: Any = None, headers: Any = None, **_: Any) -> staging.Reply:
        calls.append((url.rsplit("/", 1)[-1], body))
        if url.endswith("/v2/me"):
            return staging.Reply(204, None, {}, 1.0)
        if url.endswith("accounts:delete"):
            fresh = body["idToken"] == "fresh"
            return staging.Reply(
                200 if fresh else 400, {"error": {"message": "CREDENTIAL_TOO_OLD_LOGIN_AGAIN"}}, {}, 1.0
            )
        if url.endswith("accounts:batchDelete"):
            return staging.Reply(200, {}, {}, 1.0)
        if url.endswith("accounts:query"):
            users = [{"localId": "loadtest-a-000"}, {"localId": "real-user"}, {"localId": "smoke-b-000"}]
            return staging.Reply(200, {"userInfo": users}, {}, 1.0)
        raise AssertionError(url)

    monkeypatch.setattr(staging, "http", fake_http)
    monkeypatch.setenv("GOOGLE_QUOTA_PROJECT_HEADER", "0")
    staging._bill_project.cache_clear()
    users = [staging.TestUser("loadtest-x-000", "fresh"), staging.TestUser("loadtest-x-001", "old")]
    assert staging.delete_users(users, "https://api.example", FAKE_GOOGLE_TOKEN) == {
        "api": 2,
        "firebase": 2,
        "errors": 0,
    }
    assert ("accounts:batchDelete", {"localIds": ["loadtest-x-001"], "force": True}) in calls
    assert staging.purge_test_users(FAKE_GOOGLE_TOKEN) == 2
    assert calls[-1] == ("accounts:batchDelete", {"localIds": ["loadtest-a-000", "smoke-b-000"], "force": True})
    staging._bill_project.cache_clear()
