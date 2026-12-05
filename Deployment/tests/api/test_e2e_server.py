"""The E2E server builds the real app on fakes and serves placeholder images."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.e2e_server import build_app, placeholder_svg


def test_e2e_server_serves_the_api_the_page_and_images(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>")
    with TestClient(build_app(tmp_path, "127.0.0.1:9099")) as client:
        cfg = client.get("/api/config").json()
        assert cfg["firebase"]["projectId"] == "demo-vibespace" and cfg["auth_emulator_host"] == "127.0.0.1:9099"
        res = client.post("/api/recommendations", json={"moods": ["cozy"], "count": 3})
        assert res.status_code == 200 and res.json()["cards"][0]["poster_url"].startswith("/__e2e/img/")
        img = client.get(res.json()["cards"][0]["poster_url"])
        assert img.headers["content-type"].startswith("image/svg+xml")
        page = client.get("/swipe")
        assert "http://127.0.0.1:9099" in page.headers["content-security-policy"]
        assert client.post("/__e2e/reset").json() == {"status": "reset"}
    assert placeholder_svg("/a.jpg") != placeholder_svg("/b.jpg")
