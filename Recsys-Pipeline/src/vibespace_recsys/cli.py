"""Command line: ``python -m vibespace_recsys <command>`` (or ``vibespace-recsys``).

Exit codes: 0 = success (also "not promoted"), 1 = unexpected error, 2 = usage / config error,
3 = data error, 4 = a quality or bias gate failed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from vibespace_recsys.config import RecsysConfig, load_config
from vibespace_recsys.errors import ConfigError, DataError, GateError

LOGGER = logging.getLogger("vibespace_recsys")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "recsys_config.yaml"
EXIT_DATA, EXIT_GATE = 3, 4


class JsonFormatter(logging.Formatter):
    """One JSON object per log line (structured logging)."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise the record."""
        payload = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(json_logs: bool) -> None:
    """Plain or JSON log lines on stderr."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter() if json_logs else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    for noisy in ("matplotlib", "PIL", "alembic", "urllib3", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    """All commands."""
    parser = argparse.ArgumentParser(prog="vibespace-recsys", description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="recsys_config.yaml")
    parser.add_argument("--json-logs", action="store_true", help="structured JSON log lines")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare-data", help="5.1: build the interaction datasets in data/")

    for name, help_text in (
        ("train-two-tower", "5.2: train the two-tower model"),
        ("train-ranker", "5.3: train the ranker"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--out", help="output folder (default artifacts/)")
        p.add_argument("--no-tuned", action="store_true", help="ignore configs/tuned_params.yaml")
        if name == "train-ranker":
            p.add_argument("--two-tower-dir", help="two-tower model/ folder (default <out>/two_tower/model)")

    p = sub.add_parser("tune", help="Optuna tuning (writes configs/tuned_params.yaml)")
    p.add_argument("--model", choices=["two_tower", "ranker", "both"], default="both")
    p.add_argument("--two-tower-dir", help="two-tower model/ folder for the ranker candidates")

    sub.add_parser("report", help="bias_report.md from the trained model cards in artifacts/")

    p = sub.add_parser("run-all", help="prepare (if needed) -> train both -> bias report -> MLflow")
    p.add_argument("--out", help="output folder (default artifacts/ + reports/)")
    p.add_argument("--no-tuned", action="store_true")
    p.add_argument("--prepare", action="store_true", help="always rebuild the datasets first")

    for name, help_text in (
        ("push", "package a trained model, push it and apply the promotion rule"),
        ("champion", "show the champion pointer"),
        ("list-versions", "list registered versions"),
        ("verify", "pull the champion and verify every checksum"),
        ("rollback", "restore the previous (or a given) champion"),
        ("pull", "download and unpack a version (default: champion)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--model", choices=["two_tower", "ranker"], required=True)
        p.add_argument("--dry-run", action="store_true", help="use a local folder instead of GCP")
        p.add_argument("--registry-root", help="local registry folder for --dry-run")
        if name == "push":
            p.add_argument("--bundle-dir", help="trained model folder (default artifacts/<model>)")
        if name == "rollback":
            p.add_argument("--to", help="version to restore")
        if name == "pull":
            p.add_argument("--version")
            p.add_argument("--dest", required=True)

    p = sub.add_parser(
        "ci-run", help="CI sequence: prepare -> two-tower -> ranker -> gates -> bias -> promote"
    )
    p.add_argument("--out", default="ci-out")
    p.add_argument("--dry-run", action="store_true", help="registry in a local folder")
    p.add_argument("--registry-root", help="local registry folder for --dry-run")
    p.add_argument("--skip-prepare", action="store_true", help="use the datasets already in data/")
    p.add_argument("--explain-rows", type=int, default=None)

    p = sub.add_parser(
        "mood-eval", help="mood-session report of a trained ranker vs the champion (non-blocking)"
    )
    p.add_argument("--two-tower-dir", required=True, help="two-tower model/ folder (candidates)")
    p.add_argument("--ranker-dir", required=True, help="new ranker model/ folder")
    p.add_argument("--champion-dir", help="champion ranker bundle (default: the registry champion)")
    p.add_argument("--no-champion", action="store_true", help="report the new ranker alone")
    p.add_argument("--dry-run", action="store_true", help="registry in a local folder")
    p.add_argument("--registry-root", help="local registry folder for --dry-run")
    p.add_argument("--out", default="reports/mood_eval")

    p = sub.add_parser("benchmark", help="serving latency (p50/p95) on a bundle, or on synthetic 62k movies")
    p.add_argument("--two-tower-dir")
    p.add_argument("--ranker-dir")
    p.add_argument("--repeats", type=int, default=300)
    return parser


# ---------------------------------------------------------------------------- helpers


def _print(payload: Any) -> None:
    from vibespace_recsys.pipeline import _json_default

    print(json.dumps(payload, indent=2, default=_json_default))


def _out_dirs(cfg: RecsysConfig, out: str | None) -> tuple[Path, Path]:
    if out:
        base = Path(out).resolve()
        return base, base / "reports"
    return cfg.paths.artifacts_dir, cfg.paths.reports_dir


def _registry(cfg: RecsysConfig, args: argparse.Namespace, model: str) -> Any:
    from vibespace_recsys.registry import build_registry

    root = Path(args.registry_root).resolve() if getattr(args, "registry_root", None) else None
    return build_registry(cfg, model, dry_run=bool(getattr(args, "dry_run", False)), dry_run_root=root)


def push_model(
    cfg: RecsysConfig, registry: Any, model: str, bundle_dir: Path, out_dir: Path
) -> dict[str, Any]:
    """Package ``bundle_dir`` and run the promotion rule."""
    from vibespace_recsys.pipeline import RANKER_GATE_METRIC, TWO_TOWER_GATE_METRIC
    from vibespace_recsys.registry import package_bundle, push_and_promote

    card = json.loads((bundle_dir / "model_card.json").read_text(encoding="utf-8"))
    git_sha = (card.get("data_version") or {}).get("git_commit")
    bundle = package_bundle(bundle_dir, out_dir, git_sha, {"model": model, "contract": "C3"}, registry)
    metric = TWO_TOWER_GATE_METRIC if model == "two_tower" else RANKER_GATE_METRIC
    return push_and_promote(
        registry, bundle, card, metric, cfg.gates["promotion_tolerance"], bundle_dir / "model"
    )


# ---------------------------------------------------------------------------- commands


def cmd_train(cfg: RecsysConfig, args: argparse.Namespace) -> int:
    """train-two-tower / train-ranker."""
    from vibespace_recsys.pipeline import (
        build_context,
        result_summary,
        track,
        train_ranker_step,
        train_two_tower_step,
    )

    base, reports = _out_dirs(cfg, args.out)
    ctx = build_context(cfg)
    if args.command == "train-two-tower":
        res = train_two_tower_step(ctx, base / "two_tower", reports / "two_tower", not args.no_tuned)
        track(cfg, ctx, "two_tower", res["card"], [reports / "two_tower"])
    else:
        tt_dir = Path(args.two_tower_dir) if args.two_tower_dir else base / "two_tower" / "model"
        res = train_ranker_step(ctx, tt_dir, base / "ranker", reports / "ranker", not args.no_tuned)
        track(cfg, ctx, "ranker", res["card"], [reports / "ranker"])
    _print(result_summary(res["card"]))
    return 0 if res["card"]["gates_passed"] else EXIT_GATE


def track_prepare(cfg: RecsysConfig, summary: dict[str, Any]) -> None:
    """MLflow run for the data preparation (stats, data version, split hash)."""
    from vibespace_recsys import tracking

    try:
        tracking.setup_tracking(cfg)
        inputs = summary.get("inputs", {})
        tags = {
            "step": "data_prep",
            "split_hash": summary["split_hash"],
            **{k: inputs.get(k) for k in ("data_version_id", "ratings_dvc_md5", "catalog", "dna_source")},
        }
        with tracking.run("data_prep", tags=tags):
            tracking.log_params(summary["settings"])
            tracking.log_metrics(
                {
                    "sampled_users": summary["sampled_users"],
                    **{f"interactions_{k}": v for k, v in summary["interactions"].items()},
                    **{f"likes_{k}": v for k, v in summary["likes"].items()},
                }
            )
            tracking.log_artifacts([cfg.paths.data_dir / "data_summary.json"])
    except Exception as exc:  # pragma: no cover - tracking never fails a run
        LOGGER.warning("MLflow logging failed: %s", exc)


def track_tuning(cfg: RecsysConfig, name: str, result: dict[str, Any]) -> None:
    """Parent MLflow run per study with one nested run per trial."""
    from vibespace_recsys import tracking

    try:
        tracking.setup_tracking(cfg)
        with tracking.run(f"tuning_{name}", tags={"step": f"tuning_{name}"}):
            tracking.log_params({f"best_{k}": v for k, v in result["best_params"].items()})
            tracking.log_metrics({"best_value": result["best_value"], "minutes": result["minutes"]})
            for trial in result["trials"]:
                with tracking.run(f"{name}_trial_{trial['number']}", nested=True):
                    tracking.log_params(trial["params"])
                    tracking.log_metrics({"value": trial["value"], "seconds": trial["seconds"]})
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("MLflow logging failed: %s", exc)


def cmd_tune(cfg: RecsysConfig, args: argparse.Namespace) -> int:
    """Optuna for one or both models."""
    from vibespace_recsys.pipeline import build_context, ranking_sets, write_json
    from vibespace_recsys.tuning import tune_ranker, tune_two_tower, write_tuned_params

    ctx = build_context(cfg)
    out = cfg.reports("tuning")
    summary: dict[str, Any] = {}
    if args.model in ("two_tower", "both"):
        t = cfg.tuning["two_tower"]
        res = tune_two_tower(ctx, int(t["n_trials"]), float(t["timeout_minutes"]), int(t["max_epochs"]))
        write_json(out / "two_tower_tuning.json", res)
        write_tuned_params(cfg.tuned_params_file, res["best_params"], None)
        track_tuning(cfg, "two_tower", res)
        summary["two_tower"] = {k: res[k] for k in ("best_params", "best_value", "minutes", "importance")}
    if args.model in ("ranker", "both"):
        tt_dir = (
            Path(args.two_tower_dir)
            if args.two_tower_dir
            else cfg.paths.artifacts_dir / "two_tower" / "model"
        )
        sets = ranking_sets(ctx, tt_dir)
        t = cfg.tuning["ranker"]
        res = tune_ranker(ctx, sets, int(t["n_trials"]), float(t["timeout_minutes"]))
        write_json(out / "ranker_tuning.json", res)
        write_tuned_params(cfg.tuned_params_file, None, res["best_params"])
        track_tuning(cfg, "ranker", res)
        summary["ranker"] = {k: res[k] for k in ("best_params", "best_value", "minutes", "importance")}
    _print(summary)
    return 0


def cmd_run_all(cfg: RecsysConfig, args: argparse.Namespace) -> int:
    """prepare (if needed) -> both models -> bias report."""
    from vibespace_recsys.data import prepare_data
    from vibespace_recsys.pipeline import (
        bias_markdown,
        build_context,
        result_summary,
        track,
        train_ranker_step,
        train_two_tower_step,
    )

    if args.prepare or not (cfg.paths.data_dir / "interactions_train.parquet").is_file():
        prepare_data(cfg)
    base, reports = _out_dirs(cfg, args.out)
    ctx = build_context(cfg)
    tt = train_two_tower_step(ctx, base / "two_tower", reports / "two_tower", not args.no_tuned)
    track(cfg, ctx, "two_tower", tt["card"], [reports / "two_tower"])
    rk = train_ranker_step(
        ctx, base / "two_tower" / "model", base / "ranker", reports / "ranker", not args.no_tuned
    )
    track(cfg, ctx, "ranker", rk["card"], [reports / "ranker"])
    bias_markdown(reports / "bias" / "bias_report.md", tt["card"], rk["card"])
    _print({"two_tower": result_summary(tt["card"]), "ranker": result_summary(rk["card"])})
    return 0 if tt["card"]["gates_passed"] and rk["card"]["gates_passed"] else EXIT_GATE


def cmd_registry(cfg: RecsysConfig, args: argparse.Namespace) -> int:
    """push / champion / list-versions / verify / rollback / pull."""
    from vibespace_recsys import registry as reg

    registry = _registry(cfg, args, args.model)
    if args.command == "push":
        bundle_dir = Path(args.bundle_dir) if args.bundle_dir else cfg.paths.artifacts_dir / args.model
        result = push_model(cfg, registry, args.model, bundle_dir, cfg.artifacts("bundles", args.model))
        _print({k: v for k, v in result.items() if k != "meta"})
    elif args.command == "champion":
        _print(registry.get_champion() or {"champion": None})
    elif args.command == "list-versions":
        _print(
            [
                {k: m.get(k) for k in ("version", "status", "gate_metric_value", "sha256", "created_at")}
                for m in registry.list_versions()
            ]
        )
    elif args.command == "verify":
        _print(reg.verify_champion(registry))
    elif args.command == "rollback":
        _print(reg.rollback(registry, args.to))
    else:
        dest = Path(args.dest)
        if args.version:
            root = registry.pull(args.version, dest)
            _print({"version": args.version, "path": str(root)})
        else:
            champion, root = reg.pull_champion(registry, dest)
            _print({"champion": champion, "path": str(root)})
    return 0


def cmd_ci_run(cfg: RecsysConfig, args: argparse.Namespace) -> int:
    """Full CI sequence with ``state.json`` and ``job_summary.md`` in ``--out``."""
    from vibespace_recsys.data import prepare_data
    from vibespace_recsys.pipeline import (
        bias_markdown,
        build_context,
        train_ranker_step,
        train_two_tower_step,
        write_json,
    )

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": args.dry_run,
        "steps": {},
    }

    def mark(step: str, status: str, **info: Any) -> None:
        state["steps"][step] = {"status": status, **info}
        write_json(out / "state.json", state)

    code = 0
    try:
        if not args.skip_prepare:
            summary = prepare_data(cfg)
            mark("prepare", "passed", users=summary["sampled_users"], split_hash=summary["split_hash"])
        ctx = build_context(cfg)
        tt = train_two_tower_step(ctx, out / "two_tower", out / "reports" / "two_tower", use_tuned=True)
        mark("two_tower", "passed" if tt["card"]["gates"]["passed"] else "failed", gates=tt["card"]["gates"])
        if not tt["card"]["gates"]["passed"]:
            raise GateError("two-tower validation gate failed")
        rk = train_ranker_step(
            ctx,
            out / "two_tower" / "model",
            out / "ranker",
            out / "reports" / "ranker",
            True,
            explain_rows=args.explain_rows,
        )
        mark("ranker", "passed" if rk["card"]["gates"]["passed"] else "failed", gates=rk["card"]["gates"])
        if not rk["card"]["gates"]["passed"]:
            raise GateError("ranker validation gate failed")
        bias_markdown(out / "bias_report.md", tt["card"], rk["card"])
        bias_ok = tt["card"]["bias_gate"]["passed"] and rk["card"]["bias_gate"]["passed"]
        mark("bias", "passed" if bias_ok else "failed")
        # non-blocking: new ranker vs the champion *before* promotion, in simulated app sessions
        mood = mood_eval_report(
            cfg, args, out / "two_tower" / "model", out / "ranker" / "model", out / "reports" / "mood_eval"
        )
        mark("mood_eval", mood["status"], **{k: v for k, v in mood.items() if k != "status"})
        if not bias_ok:
            raise GateError("bias gate failed")
        results = {}
        for model in ("two_tower", "ranker"):
            registry = _registry(cfg, args, model)
            res = push_model(cfg, registry, model, out / model, out / "bundles" / model)
            results[model] = {
                "version": res["version"],
                "headline": res["headline"],
                "decision": res["decision"],
            }
            if res.get("movie_vectors"):
                results[model]["movie_vectors"] = res["movie_vectors"]
        mark("promote", "passed", results=results)
        state["headline"] = " · ".join(f"{m}: {r['headline']}" for m, r in results.items())
    except GateError as exc:
        state["headline"] = f"FAILED: {exc}"
        code = EXIT_GATE
    except DataError as exc:
        state["headline"] = f"FAILED: data error: {exc}"
        code = EXIT_DATA
    state["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(out / "state.json", state)
    (out / "job_summary.md").write_text(job_summary(state), encoding="utf-8")
    print(state["headline"])
    return code


def champion_scorer(cfg: RecsysConfig, args: argparse.Namespace, champion_dir: str | None, dest: Path) -> Any:
    """The champion ranker's ``Ranker.score``: ``champion_dir``, else the registry champion (in ``dest``)."""
    from vibespace_recsys.registry import pull_champion
    from vibespace_recsys.serving import Ranker

    if champion_dir:
        return Ranker.load(Path(champion_dir)).score
    _, root = pull_champion(_registry(cfg, args, "ranker"), dest)
    return Ranker.load(root).score


def mood_eval_report(
    cfg: RecsysConfig,
    args: argparse.Namespace,
    two_tower_dir: Path,
    ranker_dir: Path,
    out: Path,
    champion_dir: str | None = None,
) -> dict[str, Any]:
    """Mood-session report (non-blocking): every failure is returned as a status, never raised."""
    from vibespace_recsys.mood_eval import run_report

    champion = None
    note = None
    if not getattr(args, "no_champion", False):
        try:
            champion = champion_scorer(cfg, args, champion_dir, out / "_champion")
        except Exception as exc:  # noqa: BLE001 - no champion yet / no registry access: new ranker alone
            note = f"champion unavailable: {type(exc).__name__}: {exc}"
    try:
        res = run_report(
            cfg.paths.optional.get("mood_mapping_file"),
            two_tower_dir,
            ranker_dir,
            out,
            champion,
            (cfg.raw.get("mood_eval") or {}).get("intent_genres"),
        )
    except Exception as exc:  # noqa: BLE001 - a report must never fail the training run
        res = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    if note:
        res["note"] = note
    return res


def job_summary(state: dict[str, Any]) -> str:
    """Markdown for ``$GITHUB_STEP_SUMMARY`` and the notification issue."""
    lines = ["## VibeSpace recsys training run", "", f"**{state.get('headline', 'unknown')}**", ""]
    if state.get("dry_run"):
        lines += ["_Dry run: registry written to a local folder._", ""]
    lines += ["| Step | Status | Details |", "|---|---|---|"]
    for step, info in state.get("steps", {}).items():
        details = {k: v for k, v in info.items() if k != "status"}
        text = json.dumps(details, default=str)
        lines.append(f"| {step} | {info['status']} | `{text[:300]}` |")
    return "\n".join(lines) + "\n"


def cmd_benchmark(cfg: RecsysConfig, args: argparse.Namespace) -> int:
    """Serving latency report."""
    from vibespace_recsys.benchmark import run_benchmark

    _print(run_benchmark(args.two_tower_dir, args.ranker_dir, args.repeats))
    return 0


def run_command(args: argparse.Namespace) -> int:
    """Dispatch a parsed command."""
    cfg = load_config(args.config)
    if args.command == "prepare-data":
        from vibespace_recsys.data import prepare_data

        summary = prepare_data(cfg)
        track_prepare(cfg, summary)
        _print(
            {k: summary[k] for k in ("sampled_users", "interactions", "likes", "split_hash", "split_checks")}
        )
        return 0
    if args.command in ("train-two-tower", "train-ranker"):
        return cmd_train(cfg, args)
    if args.command == "tune":
        return cmd_tune(cfg, args)
    if args.command == "report":
        from vibespace_recsys.pipeline import bias_markdown

        cards = {
            m: json.loads((cfg.paths.artifacts_dir / m / "model_card.json").read_text(encoding="utf-8"))
            for m in ("two_tower", "ranker")
        }
        path = bias_markdown(cfg.reports("bias") / "bias_report.md", cards["two_tower"], cards["ranker"])
        _print({"bias_report": str(path)})
        return 0
    if args.command == "run-all":
        return cmd_run_all(cfg, args)
    if args.command == "ci-run":
        return cmd_ci_run(cfg, args)
    if args.command == "benchmark":
        return cmd_benchmark(cfg, args)
    if args.command == "mood-eval":
        res = mood_eval_report(
            cfg, args, Path(args.two_tower_dir), Path(args.ranker_dir), Path(args.out), args.champion_dir
        )
        _print(res)
        return 0
    return cmd_registry(cfg, args)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    from vibespace_model.runtime import ensure_single_openmp

    ensure_single_openmp()
    args = build_parser().parse_args(argv)
    setup_logging(args.json_logs)
    try:
        return run_command(args)
    except ConfigError as exc:
        LOGGER.error("config error: %s", exc)
        return 2
    except DataError as exc:
        LOGGER.error("data error: %s", exc)
        return EXIT_DATA
    except GateError as exc:
        LOGGER.error("gate failed: %s", exc)
        return EXIT_GATE


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
