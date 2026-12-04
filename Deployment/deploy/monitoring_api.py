"""Create or update the VibeSpace Cloud Monitoring resources from the JSON templates (standard library only).

Used by ``deploy/setup_monitoring.sh``. Talks to the Cloud Monitoring REST API with an access token
(``gcloud auth print-access-token``, passed in the ``MONITORING_TOKEN`` environment variable, never printed),
so no gcloud alpha/beta components are needed. Every resource is found by its display name (the channel by
its email address) and updated in place when it exists, so re-running is safe:

1. email notification channel   (``deploy/monitoring/channel_email.json``)
2. uptime check on ``/health``    (``uptime_check.json``)
3. three alert policies          (``alert_5xx_rate.json``, ``alert_p95_latency.json``, ``alert_uptime.json``)
4. the dashboard                 (``dashboard.json``)

Templates use ``${NAME}`` placeholders (``PROJECT_ID``, ``SERVICE``, ``REGION``, ``HOST``, ``ALERT_EMAIL``,
``CHANNEL``, ``CHECK_ID``). The resource names are written to ``deploy/monitoring/resources.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import string
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

TEMPLATES = Path(__file__).resolve().parent / "monitoring"
API_V3 = "https://monitoring.googleapis.com/v3"
API_V1 = "https://monitoring.googleapis.com/v1"
ALERTS = ("alert_5xx_rate.json", "alert_p95_latency.json", "alert_uptime.json")
Http = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


class MonitoringError(RuntimeError):
    """A Cloud Monitoring API call failed."""


def render(path: Path, values: dict[str, str]) -> dict[str, Any]:
    """Template file with every ``${NAME}`` replaced (JSON-escaped); unknown placeholders are an error."""
    escaped = {k: json.dumps(str(v))[1:-1] for k, v in values.items()}
    try:
        text = string.Template(path.read_text(encoding="utf-8")).substitute(escaped)
    except KeyError as exc:
        raise MonitoringError(f"{path.name}: no value for placeholder {exc}") from exc
    return json.loads(text)


def make_http(token: str, opener: Callable[..., Any] = urllib.request.urlopen) -> Http:
    """JSON-over-HTTPS caller with a bearer token."""

    def call(method: str, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, method=method)  # noqa: S310 - fixed https API
        request.add_header("Authorization", f"Bearer {token}")
        request.add_header("Content-Type", "application/json")
        try:
            with opener(request, timeout=60) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:600]
            raise MonitoringError(f"{method} {url.split('?')[0]} -> HTTP {exc.code}: {detail}") from exc
        return json.loads(raw or b"{}")

    return call


def list_all(http: Http, url: str, key: str) -> list[dict[str, Any]]:
    """Every item of a paged list call."""
    items: list[dict[str, Any]] = []
    token = ""
    while True:
        page = http("GET", url + (f"?pageToken={urllib.parse.quote(token)}" if token else ""), None)
        items.extend(page.get(key, []))
        token = page.get("nextPageToken", "")
        if not token:
            return items


def upsert(
    http: Http,
    collection_url: str,
    key: str,
    body: dict[str, Any],
    match: Callable[[dict], bool],
    api_root: str = API_V3,
    keep: tuple[str, ...] = (),
) -> tuple[str, str]:
    """Create ``body`` or update the existing item that ``match`` selects; ``(name, "created"|"updated")``."""
    existing = next((item for item in list_all(http, collection_url, key) if match(item)), None)
    if existing is None:
        created = http("POST", collection_url, body)
        return created["name"], "created"
    merged = {**body, **{k: existing[k] for k in keep if k in existing}, "name": existing["name"]}
    http("PATCH", f"{api_root}/{existing['name']}", merged)
    return existing["name"], "updated"


def apply(values: dict[str, str], http: Http, templates: Path = TEMPLATES) -> dict[str, Any]:
    """Create/update all resources; returns their names and what was done."""
    project = values["PROJECT_ID"]
    base = f"{API_V3}/projects/{project}"
    done: dict[str, Any] = {"project": project}

    channel = render(templates / "channel_email.json", values)
    email = channel["labels"]["email_address"]
    name, action = upsert(
        http,
        f"{base}/notificationChannels",
        "notificationChannels",
        channel,
        lambda c: c.get("type") == "email" and c.get("labels", {}).get("email_address") == email,
    )
    done["channel"] = {"name": name, "action": action, "email": email}
    values = {**values, "CHANNEL": name}

    check = render(templates / "uptime_check.json", values)
    name, action = upsert(
        http,
        f"{base}/uptimeCheckConfigs",
        "uptimeCheckConfigs",
        check,
        lambda c: c.get("displayName") == check["displayName"],
    )
    if action == "updated":  # monitoredResource / selected regions cannot change on an existing check
        update = {k: v for k, v in check.items() if k not in ("monitoredResource",)}
        mask = ",".join(k for k in update if k not in ("userLabels",))
        http("PATCH", f"{API_V3}/{name}?updateMask={urllib.parse.quote(mask)}", update)
    done["uptime_check"] = {"name": name, "action": action, "check_id": name.rsplit("/", 1)[-1]}
    values = {**values, "CHECK_ID": done["uptime_check"]["check_id"]}

    done["alert_policies"] = []
    for file_name in ALERTS:
        policy = render(templates / file_name, values)
        name, action = upsert(
            http,
            f"{base}/alertPolicies",
            "alertPolicies",
            policy,
            lambda p, title=policy["displayName"]: p.get("displayName") == title,
        )
        done["alert_policies"].append({"name": name, "action": action, "displayName": policy["displayName"]})

    dashboard = render(templates / "dashboard.json", values)
    name, action = upsert(
        http,
        f"{API_V1}/projects/{project}/dashboards",
        "dashboards",
        dashboard,
        lambda d: d.get("displayName") == dashboard["displayName"],
        API_V1,
        keep=("etag",),
    )
    dash_id = name.rsplit("/", 1)[-1]
    done["dashboard"] = {
        "name": name,
        "action": action,
        "url": f"https://console.cloud.google.com/monitoring/dashboards/builder/{dash_id}?project={project}",
    }
    return done


def main(argv: list[str] | None = None, http: Http | None = None) -> int:
    """CLI: values come from options; the token from ``MONITORING_TOKEN``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--service", default="vibespace-api")
    parser.add_argument("--region", default="us-east1")
    parser.add_argument("--host", required=True, help="service host name (no scheme)")
    parser.add_argument("--email", required=True)
    parser.add_argument("--out", default=str(TEMPLATES / "resources.json"))
    parser.add_argument("--templates", default=str(TEMPLATES))
    args = parser.parse_args(argv)
    if http is None:
        token = os.environ.get("MONITORING_TOKEN", "")
        if not token:
            parser.error("MONITORING_TOKEN is not set")
        http = make_http(token)
    values = {
        "PROJECT_ID": args.project,
        "SERVICE": args.service,
        "REGION": args.region,
        "HOST": args.host.removeprefix("https://").rstrip("/"),
        "ALERT_EMAIL": args.email,
    }
    try:
        result = apply(values, http, Path(args.templates))
    except MonitoringError as exc:
        print(f"monitoring setup failed: {exc}")
        return 1
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
