"""A promoted champion must start deploy.yml from the training job (monitor-dispatched runs never fire workflow_run)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts import deploy_after_promote as dap

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
MAIN = "refs/heads/main"


def _recsys_state(two_tower: bool, ranker: bool, status: str = "passed") -> dict:
    results = {
        "two_tower": {"version": "v1", "headline": "x", "decision": {"promote": two_tower}},
        "ranker": {"version": "v2", "headline": "y", "decision": {"promote": ranker}},
    }
    return {"steps": {"promote": {"status": status, "results": results}}}


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ("promoted", "if-changed"),
        ("not_promoted", "none"),
        ("bias_failed", "none"),
        ("validation_failed", "none"),
        ("pipeline_error", "none"),
        (None, "none"),
    ],
)
def test_model_decision(event: str | None, expected: str) -> None:
    assert dap.decide("model", {"event": event} if event else {}, MAIN, dry_run=False) == expected


@pytest.mark.parametrize(
    ("two_tower", "ranker", "expected"),
    [(True, False, "force"), (False, True, "force"), (True, True, "force"), (False, False, "none")],
)
def test_recsys_decision(two_tower: bool, ranker: bool, expected: str) -> None:
    assert dap.decide("recsys", _recsys_state(two_tower, ranker), MAIN, dry_run=False) == expected


def test_recsys_failed_gate_never_deploys() -> None:
    assert dap.decide("recsys", {"steps": {"bias": {"status": "failed"}}}, MAIN, dry_run=False) == "none"
    assert dap.decide("recsys", _recsys_state(True, True, status="failed"), MAIN, dry_run=False) == "none"


@pytest.mark.parametrize("kind,state", [("model", {"event": "promoted"}), ("recsys", _recsys_state(True, True))])
def test_dry_run_and_other_branches_never_deploy(kind: str, state: dict) -> None:
    assert dap.decide(kind, state, MAIN, dry_run=True) == "none"
    assert dap.decide(kind, state, "refs/heads/model-experiment", dry_run=False) == "none"


def test_cli_reads_state_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"event": "promoted"}))
    assert dap.main(["--kind", "model", "--state", str(state), "--ref", MAIN]) == 0
    assert capsys.readouterr().out.strip() == "deploy=if-changed"
    assert dap.main(["--kind", "model", "--state", str(tmp_path / "missing.json"), "--ref", MAIN]) == 0
    assert capsys.readouterr().out.strip() == "deploy=none"


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


@pytest.mark.parametrize("name,kind", [("model-train.yml", "model"), ("recsys-train.yml", "recsys")])
def test_training_workflows_start_deploy(name: str, kind: str) -> None:
    wf = _workflow(name)
    assert wf["permissions"].get("actions") == "write", f"{name} needs actions: write to start deploy.yml"
    steps = wf["jobs"]["train"]["steps"]
    names = [s.get("name", "") for s in steps]
    deploy = next(s for s in steps if s.get("id") == "deploy")
    script = deploy["run"]
    assert f"deploy_after_promote.py --kind {kind}" in script
    assert "gh workflow run deploy.yml" in script and "GH_TOKEN" in deploy["env"]
    assert '--dry-run "${DRY_RUN:-false}"' in script
    # after the promotion (and, for Movie DNA, after the catalog DNA it serves is published)
    promote_step = "Full-catalog Movie DNA" if kind == "model" else "Data prep, training, gates, bias and promotion"
    assert names.index(deploy["name"]) > next(i for i, n in enumerate(names) if n.startswith(promote_step))


def test_deploy_has_one_trigger_per_promotion() -> None:
    triggers = _workflow("deploy.yml")[True]  # PyYAML reads the `on:` key as True
    assert "workflow_run" not in triggers, "training already dispatches deploy.yml; workflow_run deploys twice"
    assert {"force", "dry_run"} <= set(triggers["workflow_dispatch"]["inputs"])
