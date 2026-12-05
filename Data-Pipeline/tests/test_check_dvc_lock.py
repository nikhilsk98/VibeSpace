"""Tests for scripts.check_dvc_lock (stale dvc.lock detection without data)."""

from __future__ import annotations

import hashlib

import yaml

from scripts import check_dvc_lock as chk


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()  # noqa: S324


def _project(tmp_path, code="print('a')\n", report="# r\n"):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "step.py").write_text(code)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "r.md").write_text(report)
    dvc_yaml = {
        "stages": {
            "step": {
                "cmd": "x",
                "deps": ["scripts/step.py", "data/raw"],
                "outs": ["data/out.parquet", {"reports/r.md": {"cache": False}}, {"data/cache": {"persist": True}}],
            }
        }
    }
    lock = {
        "schema": "2.0",
        "stages": {
            "step": {
                "cmd": "x",
                "deps": [
                    {"path": "scripts/step.py", "md5": _md5("print('a')\n")},
                    {"path": "data/raw", "md5": "abc.dir"},
                ],
                "outs": [{"path": "data/out.parquet", "md5": "0" * 32}, {"path": "reports/r.md", "md5": _md5("# r\n")}],
            }
        },
    }
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump(dvc_yaml))
    (tmp_path / "dvc.lock").write_text(yaml.safe_dump(lock))
    return tmp_path


def test_up_to_date_lock_passes(tmp_path, capsys):
    root = _project(tmp_path)
    assert chk.main(["--lock", str(root / "dvc.lock"), "--yaml", str(root / "dvc.yaml")]) == 0
    assert "up to date" in capsys.readouterr().out


def test_changed_code_and_report_fail_with_stage_names(tmp_path, capsys):
    root = _project(tmp_path)
    (root / "scripts" / "step.py").write_text("print('b')\n")
    (root / "reports" / "r.md").write_text("# changed\n")
    assert chk.main(["--lock", str(root / "dvc.lock"), "--yaml", str(root / "dvc.yaml"), "--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "Stale dvc.lock: 2 entries in 1 stage(s): step" in out
    assert "dep scripts/step.py" in out and "out reports/r.md" in out


def test_missing_file_and_directory_hashes(tmp_path):
    root = _project(tmp_path)
    (root / "scripts" / "step.py").unlink()
    lock = chk.load_yaml(root / "dvc.lock")
    lock["stages"]["step"]["deps"].append({"path": "configs/dir", "md5": "abc.dir"})
    found = chk.check_lock(lock, chk.load_yaml(root / "dvc.yaml"), root)
    assert [(m.path, m.actual) for m in found] == [("scripts/step.py", None)]  # data and .dir hashes skipped


def test_helpers(tmp_path):
    assert chk.is_data_path("data/x") and not chk.is_data_path("scripts/x.py")
    (tmp_path / "e.yaml").write_text("")
    assert chk.load_yaml(tmp_path / "e.yaml") == {}
    outs = ["a", {"b": {"cache": False}}, {"c": None}]
    assert chk.git_tracked_outs({"stages": {"s": {"outs": outs}}}) == {"s": {"b"}}


def test_repository_lock_is_current():
    """The committed dvc.lock matches the committed code (what the CI job enforces)."""
    assert (
        chk.check_lock(
            chk.load_yaml(chk.PIPELINE_ROOT / "dvc.lock"),
            chk.load_yaml(chk.PIPELINE_ROOT / "dvc.yaml"),
            chk.PIPELINE_ROOT,
        )
        == []
    )
