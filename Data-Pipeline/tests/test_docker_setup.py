"""Airflow Docker setup: `dvc push` with the host's read-only application-default login (no key files)."""

from __future__ import annotations

import re

import yaml

from scripts.config import PIPELINE_ROOT


def _common() -> dict:
    compose = yaml.safe_load((PIPELINE_ROOT / "docker-compose.yaml").read_text())
    return compose["x-airflow-common"]


def test_gcloud_login_is_mounted_read_only():
    common = _common()
    mounts = [v for v in common["volumes"] if "/opt/gcloud" in v]
    assert mounts == ["${GCLOUD_CONFIG_DIR:-~/.config/gcloud}:/opt/gcloud:ro"]
    env = common["environment"]
    assert env["GOOGLE_APPLICATION_CREDENTIALS"] == "/opt/gcloud/application_default_credentials.json"


def test_sample_runs_do_not_push_by_default():
    assert _common()["environment"]["DVC_PUSH"] == "${DVC_PUSH:-false}"
    example = (PIPELINE_ROOT / ".env.example").read_text()
    assert not re.search(r"^DVC_PUSH=true", example, re.M)  # only a commented hint


def test_every_airflow_service_shares_the_mount():
    compose = yaml.safe_load((PIPELINE_ROOT / "docker-compose.yaml").read_text())
    airflow = [s for name, s in compose["services"].items() if name.startswith("airflow")]
    assert airflow and all("/opt/gcloud" in " ".join(s.get("volumes", _common()["volumes"])) for s in airflow)


def test_image_has_the_same_dvc_gs_pin_as_dev():
    dev = re.search(r"^dvc-gs==([\d.]+)", (PIPELINE_ROOT / "requirements-dev.txt").read_text(), re.M)
    image = re.search(r'"dvc-gs==([\d.]+)"', (PIPELINE_ROOT / "Dockerfile").read_text())
    assert dev and image and dev.group(1) == image.group(1)
