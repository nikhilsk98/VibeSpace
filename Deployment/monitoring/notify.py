"""Notifications for deployment and monitoring events (standard library only).

Events and where they go:

| event                  | GitHub issue title                         | when                                      |
|------------------------|--------------------------------------------|-------------------------------------------|
| ``deployed``           | New model deployed: <version>              | deploy.yml moved 100% traffic             |
| ``rolled_back``        | Deployment rolled back: <reason>           | smoke test failed, traffic kept           |
| ``canary_rolled_back`` | Canary rolled back: <reason>               | canary breach, traffic back on stable     |
| ``deploy_failed``      | Deployment failed: <reason>                | first deploy failed / pipeline error      |
| ``drift_detected``     | Drift/decay detected: <reasons>            | monitor decision is drift or decay        |
| ``retraining_triggered`` | Retraining triggered: <reasons>          | monitor.yml dispatched model-train.yml    |
| ``recsys_quality_drop`` | Recsys quality drop: <reasons>            | like-rate / NDCG drop or feature drift    |
| ``recsys_retraining_triggered`` | Recsys retraining triggered: <reasons> | monitor.yml dispatched recsys-train.yml |

Issues are opened by the workflows with ``GITHUB_TOKEN`` (repository watchers get an email). Slack is optional:
:func:`send_slack` is a no-op unless a webhook URL is given (secret ``SLACK_WEBHOOK_URL``).

CLI (used by the workflows)::

    python3 monitoring/notify.py --event deployed --deploy-status deploy/last_deploy.json \
        --run-url URL --out notify-out [--slack]
    python3 monitoring/notify.py --event retraining_triggered --decision monitoring-out/decision.json --out notify-out

writes ``notify-out/title.txt`` and ``notify-out/body.md`` (and posts to Slack with ``--slack`` when the
``SLACK_WEBHOOK_URL`` environment variable is set).
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

EVENTS = (
    "deployed",
    "rolled_back",
    "canary_rolled_back",
    "deploy_failed",
    "drift_detected",
    "retraining_triggered",
    "recsys_quality_drop",
    "recsys_retraining_triggered",
)
RECSYS_EVENTS = ("recsys_quality_drop", "recsys_retraining_triggered")
MAX_TITLE = 120


def _short(text: str, limit: int = MAX_TITLE) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _reasons(decision: dict[str, Any]) -> list[str]:
    return [str(r) for r in decision.get("reasons") or []]


def build_issue(event: str, context: dict[str, Any]) -> tuple[str, str]:
    """Issue title and Markdown body for an event.

    ``context`` keys: ``status`` (deploy status JSON), ``decision`` (monitor decision JSON), ``run_url``,
    ``train_run`` (description of the dispatched training run).
    """
    if event not in EVENTS:
        raise ValueError(f"unknown event '{event}'; choose from {EVENTS}")
    status = context.get("status") or {}
    decision = context.get("decision") or {}
    run_url = context.get("run_url")
    lines: list[str] = []

    if event in ("deployed", "rolled_back", "canary_rolled_back", "deploy_failed"):
        version = status.get("model_version") or "unknown"
        if event == "deployed":
            title = f"New model deployed: {version}"
            lines.append(f"The VibeSpace API now serves model **{version}** with 100% of the traffic.")
        elif event == "rolled_back":
            title = f"Deployment rolled back: {status.get('reason') or 'smoke test failed'}"
            lines.append(
                f"The new revision for model **{version}** failed the smoke test, so it received **no traffic**. "
                f"The service keeps serving the previous revision `{status.get('previous_revision')}`."
            )
        elif event == "canary_rolled_back":
            title = f"Canary rolled back: {status.get('reason') or 'canary breach'}"
            lines.append(
                f"The canary for model **{version}** breached a threshold, so traffic went back to the stable "
                f"revision `{status.get('previous_revision')}` (100%). The failed revision keeps 0% traffic."
            )
        else:
            title = f"Deployment failed: {status.get('reason') or 'see the workflow run'}"
            lines.append(f"Deploying model **{version}** failed. Nothing changed for users if a revision was live.")
        lines += [
            "",
            "| field | value |",
            "|---|---|",
            f"| model version | `{version}` |",
            f"| revision | `{status.get('revision')}` |",
            f"| previous revision | `{status.get('previous_revision')}` |",
            f"| service URL | {status.get('url')} |",
            f"| image | `{status.get('image')}` |",
            f"| recorded at | {status.get('recorded_at')} |",
        ]
        smoke = status.get("smoke") or {}
        if isinstance(smoke, dict) and smoke.get("checks"):
            lines += ["", "Smoke test:", ""]
            lines += [f"- {'✅' if c['passed'] else '❌'} {c['check']}: {c['detail']}" for c in smoke["checks"]]
        canary = status.get("canary") or {}
        if isinstance(canary, dict) and canary.get("steps"):
            lines += ["", f"Canary steps (Cloud Monitoring {canary.get('monitoring')}):", ""]
            for step in canary["steps"]:
                probes = step.get("probes") or {}
                breaches = "; ".join(step.get("breaches") or []) or "healthy"
                lines.append(
                    f"- {step.get('percent')}%: {probes.get('errors')}/{probes.get('requests')} probe 5xx, {breaches}"
                )
    elif event in RECSYS_EVENTS:
        reasons = _reasons(decision)
        joined = "; ".join(reasons) or str(decision.get("decision"))
        title = (
            f"Recsys retraining triggered: {joined}"
            if event == "recsys_retraining_triggered"
            else f"Recsys quality drop: {joined}"
        )
        cur, base = decision.get("current") or {}, decision.get("baseline") or {}
        lines.append(
            f"The daily recommender monitor decided **{decision.get('decision')}** "
            f"({cur.get('swipes', 0)} swipes since {decision.get('window_start')} vs {base.get('swipes', 0)} "
            f"in the baseline window from {decision.get('baseline_start')})."
        )
        lines += ["", "Reasons:", ""] + [f"- {r}" for r in reasons]
        lines += [
            "",
            "| metric | current | baseline |",
            "|---|---|---|",
            f"| like-rate | {cur.get('like_rate')} | {base.get('like_rate')} |",
            f"| online NDCG@10 | {cur.get('ndcg')} | {base.get('ndcg')} |",
        ]
        per_model = cur.get("per_model") or {}
        if per_model:
            lines += ["", "| retriever + ranker | swipes | like-rate |", "|---|---|---|"]
            lines += [f"| `{k}` | {v['swipes']} | {v['like_rate']} |" for k, v in sorted(per_model.items())]
        if event == "recsys_retraining_triggered":
            lines += ["", "`recsys-train.yml` was dispatched (two-tower + ranker, promoted only through its gates)."]
        if context.get("train_run"):
            lines.append(f"\nTraining run: {context['train_run']}")
    else:
        reasons = _reasons(decision)
        kind = decision.get("decision", "drift")
        joined = "; ".join(reasons) or kind
        title = (
            f"Retraining triggered: {joined}" if event == "retraining_triggered" else f"Drift/decay detected: {joined}"
        )
        lines.append(
            f"The daily monitor of the VibeSpace API decided **{kind}** for model "
            f"`{decision.get('model_version')}` ({decision.get('requests', 0)} requests between "
            f"{decision.get('window_start')} and {decision.get('window_end')})."
        )
        lines += ["", "Reasons:", ""] + [f"- {r}" for r in reasons]
        drift = decision.get("drift") or {}
        if drift.get("psi"):
            lines += ["", "| feature | PSI |", "|---|---|"]
            lines += [f"| {k} | {v:.3f} |" for k, v in sorted(drift["psi"].items())]
        if drift.get("drift_share") is not None:
            lines.append(f"\nShare of drifted input features (Evidently): {drift['drift_share']:.2f}")
        decay = decision.get("decay") or {}
        if decay.get("evaluated"):
            lines.append(
                f"\nDecay check: MAE {decay.get('mae'):.4f} on {decay.get('new_movies')} newly labelled movies vs "
                f"champion validation MAE {decay.get('champion_val_mae'):.4f} "
                f"(limit {decay.get('limit'):.4f})."
            )
        if event == "retraining_triggered":
            lines += [
                "",
                "`model-train.yml` was dispatched: it pulls the latest DVC data, retrains, runs the validation and "
                "bias gates and promotes the new model only if it is at least as good as the champion. "
                "`deploy.yml` then redeploys automatically when the champion changed.",
            ]
            if context.get("train_run"):
                lines.append(f"\nTraining run: {context['train_run']}")
    if run_url:
        lines += ["", f"Workflow run: {run_url}"]
    lines += ["", "_Opened automatically by the VibeSpace deployment workflows._"]
    return _short(title), "\n".join(lines) + "\n"


def slack_payload(event: str, context: dict[str, Any]) -> dict[str, Any]:
    """Slack incoming-webhook payload (title + first lines of the body)."""
    title, body = build_issue(event, context)
    summary = "\n".join(line for line in body.splitlines()[:6] if line.strip() and not line.startswith("|"))
    return {"text": f"*{title}*\n{summary}"}


Opener = Callable[..., Any]


def send_slack(payload: dict[str, Any], webhook: str | None, opener: Opener | None = None) -> bool:
    """POST the payload; returns False (and does nothing) without a webhook URL."""
    if not webhook:
        return False
    if not webhook.startswith("https://"):
        raise ValueError("the Slack webhook URL must start with https://")
    request = urllib.request.Request(  # noqa: S310 - https only, checked above
        webhook,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    (opener or urllib.request.urlopen)(request, timeout=10)
    return True


def _read_json(path: str | None) -> dict[str, Any]:
    if not path or not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def event_for_status(status: dict[str, Any]) -> str | None:
    """Notification event for a deploy status (None for skipped / dry runs)."""
    return {
        "deployed": "deployed",
        "rolled_back": "rolled_back",
        "canary_rolled_back": "canary_rolled_back",
        "failed": "deploy_failed",
    }.get(str(status.get("status")))


def main(argv: list[str] | None = None, opener: Opener | None = None) -> int:
    """Write ``title.txt`` / ``body.md`` (and optionally post to Slack)."""
    parser = argparse.ArgumentParser(description="VibeSpace notifications")
    parser.add_argument("--event", choices=[*EVENTS, "auto"], required=True, help="auto: from --deploy-status")
    parser.add_argument("--deploy-status")
    parser.add_argument("--decision")
    parser.add_argument("--run-url")
    parser.add_argument("--train-run")
    parser.add_argument("--out", default="notify-out")
    parser.add_argument("--slack", action="store_true", help="post to SLACK_WEBHOOK_URL when it is set")
    args = parser.parse_args(argv)

    context = {
        "status": _read_json(args.deploy_status),
        "decision": _read_json(args.decision),
        "run_url": args.run_url,
        "train_run": args.train_run,
    }
    event = event_for_status(context["status"]) if args.event == "auto" else args.event
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if event is None:
        (out / "event.txt").write_text("none\n", encoding="utf-8")
        print("no notification for this deploy status")
        return 0
    title, body = build_issue(event, context)
    (out / "event.txt").write_text(event + "\n", encoding="utf-8")
    (out / "title.txt").write_text(title + "\n", encoding="utf-8")
    (out / "body.md").write_text(body, encoding="utf-8")
    print(title)
    if args.slack:
        sent = send_slack(slack_payload(event, context), os.environ.get("SLACK_WEBHOOK_URL"), opener)
        print("Slack: sent" if sent else "Slack: skipped (no SLACK_WEBHOOK_URL)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
