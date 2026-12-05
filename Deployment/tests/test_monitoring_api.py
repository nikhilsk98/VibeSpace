"""Cloud Monitoring setup: templates render to valid resources; create-then-update is idempotent (fake API)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from deploy import monitoring_api as api

VALUES = {
    "PROJECT_ID": "p1",
    "SERVICE": "vibespace-api",
    "REGION": "us-east1",
    "HOST": "vibespace-api-abc.a.run.app",
    "ALERT_EMAIL": "alerts@example.com",
    "CHANNEL": "projects/p1/notificationChannels/1",
    "CHECK_ID": "check-1",
}


class FakeApi:
    """In-memory Cloud Monitoring API (list, create, patch)."""

    def __init__(self) -> None:
        self.items: dict[str, list[dict[str, Any]]] = {}
        self.calls: list[tuple[str, str]] = []
        self.counter = 0

    def __call__(self, method: str, url: str, body: dict[str, Any] | None) -> dict[str, Any]:
        self.calls.append((method, url))
        path = url.split("?")[0].split(".com/", 1)[1].split("/", 1)[1]
        if method == "GET":
            key = path.rsplit("/", 1)[-1]
            if "pageToken" in url:
                return {key: []}
            return {key: self.items.get(key, []), **({"nextPageToken": "t"} if key == "alertPolicies" else {})}
        if method == "POST":
            key = path.rsplit("/", 1)[-1]
            self.counter += 1
            name = (body or {})["name"] if key == "metrics" else f"{path}/{key[:4]}{self.counter}"
            item = {**(body or {}), "name": name, "etag": "e1"}
            self.items.setdefault(key, []).append(item)
            return item
        if method == "PUT":
            key = path.split("/")[-2]
            self.items[key] = [i for i in self.items[key] if not path.endswith("/" + i["name"])] + [dict(body or {})]
            return {}
        if method == "PATCH":
            key = path.split("/")[-2]
            for i, item in enumerate(self.items[key]):
                if item["name"] == path:
                    self.items[key][i] = {**item, **(body or {})}
            return {}
        raise AssertionError(method)


@pytest.mark.parametrize("name", sorted(p.name for p in api.TEMPLATES.glob("*.json") if p.name != "resources.json"))
def test_templates_render(name: str) -> None:
    rendered = api.render(api.TEMPLATES / name, VALUES)
    assert "${" not in json.dumps(rendered) and rendered.get("displayName")


def test_alert_thresholds_match_the_spec() -> None:
    five = api.render(api.TEMPLATES / "alert_5xx_rate.json", VALUES)["conditions"][0]
    assert (
        "[5m]" in five["conditionPrometheusQueryLanguage"]["query"]
        and "> 0.05" in five["conditionPrometheusQueryLanguage"]["query"]
    )
    p95 = api.render(api.TEMPLATES / "alert_p95_latency.json", VALUES)["conditions"][0]["conditionThreshold"]
    assert p95["thresholdValue"] == 3000 and p95["aggregations"][0]["alignmentPeriod"] == "600s"
    uptime = api.render(api.TEMPLATES / "alert_uptime.json", VALUES)["conditions"][0]["conditionThreshold"]
    assert 'check_id = "check-1"' in uptime["filter"]
    dash = api.render(api.TEMPLATES / "dashboard.json", VALUES)
    titles = " ".join(t["widget"]["title"] for t in dash["mosaicLayout"]["tiles"])
    for word in ("Requests", "p50", "5xx", "Instances", "memory", "startup"):
        assert word in titles


def test_render_unknown_placeholder(tmp_path: Path) -> None:
    (tmp_path / "t.json").write_text('{"a": "${NOPE}"}')
    with pytest.raises(api.MonitoringError, match="NOPE"):
        api.render(tmp_path / "t.json", VALUES)
    (tmp_path / "q.json").write_text('{"a": "${PROJECT_ID}"}')
    assert api.render(tmp_path / "q.json", {"PROJECT_ID": 'x"y'}) == {"a": 'x"y'}


def test_apply_creates_then_updates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeApi()
    first = api.apply({k: v for k, v in VALUES.items() if k != "CHANNEL"}, fake)
    assert first["channel"]["action"] == "created" and first["uptime_check"]["action"] == "created"
    assert [p["action"] for p in first["alert_policies"]] == ["created"] * 4
    assert [m["action"] for m in first["log_metrics"]] == ["created"] * 4
    assert {m["name"] for m in fake.items["metrics"]} == {
        "vibespace_likes",
        "vibespace_room_completions",
        "vibespace_session_length",
        "vibespace_swipes",
    }
    policy = fake.items["alertPolicies"][0]
    assert policy["notificationChannels"] == [first["channel"]["name"]]
    uptime_policy = fake.items["alertPolicies"][2]
    assert first["uptime_check"]["check_id"] in uptime_policy["conditions"][0]["conditionThreshold"]["filter"]
    assert first["dashboard"]["url"].startswith("https://console.cloud.google.com/monitoring/dashboards/")

    out = tmp_path / "resources.json"
    args = ["--project", "p1", "--host", "https://vibespace-api-abc.a.run.app/", "--email", "alerts@example.com"]
    assert api.main([*args, "--out", str(out)], http=fake) == 0
    second = json.loads(out.read_text())
    assert second["channel"]["action"] == "updated" and second["dashboard"]["action"] == "updated"
    assert len(fake.items["alertPolicies"]) == 4 and len(fake.items["dashboards"]) == 1
    assert [m["action"] for m in second["log_metrics"]] == ["updated"] * 4 and len(fake.items["metrics"]) == 4
    assert any(m == "PATCH" and "updateMask=" in u for m, u in fake.calls)
    assert fake.items["dashboards"][0]["etag"] == "e1"


def test_existing_channel_is_reused(tmp_path: Path) -> None:
    fake = FakeApi()
    out = tmp_path / "r.json"
    channel = "projects/p1/notificationChannels/77"
    assert api.main(["--project", "p1", "--host", "h", "--channel", channel, "--out", str(out)], http=fake) == 0
    result = json.loads(out.read_text())
    assert result["channel"] == {"name": channel, "action": "reused"} and "notificationChannels" not in fake.items
    assert all(p["notificationChannels"] == [channel] for p in fake.items["alertPolicies"])


def test_like_rate_alert_and_metrics_templates() -> None:
    alert = api.render(api.TEMPLATES / "alert_like_rate.json", VALUES)
    query = alert["conditions"][0]["conditionPrometheusQueryLanguage"]["query"]
    assert "< 0.7 *" in query and "[1d] offset 1h" in query and "> 50" in query
    for path in sorted((api.TEMPLATES / "metrics").glob("*.json")):
        metric = api.render(path, VALUES)
        assert metric["name"] == path.stem and 'service_name="vibespace-api"' in metric["filter"]
        assert "NOT jsonPayload.simulation:*" in metric["filter"]
        labels = {label["key"] for label in metric["metricDescriptor"].get("labels", [])}
        assert labels == set(metric.get("labelExtractors", {}))
    swipes = api.render(api.TEMPLATES / "metrics" / "vibespace_swipes.json", VALUES)
    assert {"mood", "retriever_version", "ranker_version"} <= set(swipes["labelExtractors"])
    dash = api.render(api.TEMPLATES / "dashboard.json", VALUES)
    titles = " ".join(t["widget"]["title"] for t in dash["mosaicLayout"]["tiles"])
    for word in (
        "Swipes per hour by mood",
        "Like-rate by mood",
        "retriever / ranker version",
        "Session length",
        "Room",
    ):
        assert word in titles


def test_main_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MONITORING_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        api.main(["--project", "p", "--host", "h", "--email", "e"])

    def broken(method: str, url: str, body: Any) -> dict[str, Any]:
        raise api.MonitoringError("HTTP 403: denied")

    assert (
        api.main(["--project", "p", "--host", "h", "--email", "e", "--out", str(tmp_path / "r.json")], http=broken) == 1
    )


def test_make_http_sends_token_and_reports_errors() -> None:
    seen: list[Any] = []

    class Response(io.BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def opener(request: Any, timeout: int) -> Response:
        seen.append(request)
        if request.get_method() == "DELETE":
            raise urllib.error.HTTPError(request.full_url, 404, "nf", {}, io.BytesIO(b'{"error": "missing"}'))
        return Response(b'{"ok": true}')

    http = api.make_http("tok", opener)
    assert http("POST", "https://monitoring.googleapis.com/v3/x", {"a": 1}) == {"ok": True}
    assert seen[0].get_header("Authorization") == "Bearer tok" and json.loads(seen[0].data) == {"a": 1}
    with pytest.raises(api.MonitoringError, match="HTTP 404"):
        http("DELETE", "https://monitoring.googleapis.com/v3/x?y=1", None)
