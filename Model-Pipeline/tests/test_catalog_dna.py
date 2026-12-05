"""v1.1 predict-catalog (contract C2): schema, label/prediction logic, encoder guard, publish + pointer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vibespace_model import catalog_dna as cd
from vibespace_model.cli import EXIT_OK, main
from vibespace_model.config import DNA_DIMENSIONS
from vibespace_model.errors import DataValidationError
from vibespace_model.registry import LocalBackend, RegistryError, sha256_file
from vibespace_model.select import build_model_card, save_bundle, validation_gate
from vibespace_model.train import fit_model, prepare

TARGETS = list(DNA_DIMENSIONS)


def _table(n_label: int = 2, n_pred: int = 2) -> pd.DataFrame:
    ids = np.arange(1, n_label + n_pred + 1)
    catalog = pd.DataFrame({"movieId": ids})
    preds = np.full((len(ids), 12), 0.4)
    labels = pd.DataFrame({"movieId": ids[:n_label], **{t: [0.9] * n_label for t in TARGETS}})
    return cd.build_catalog_dna(catalog, preds, labels, TARGETS, "v-test")


def test_final_score_is_label_when_labelled_else_prediction() -> None:
    table = _table()
    assert list(table.columns[:2]) == ["movieId", "dna_energy"] and table.columns[-1] == "model_version"
    assert table["dna_source"].tolist() == ["label", "label", "predicted", "predicted"]
    assert (table.loc[table.dna_source == "label", "dna_humor"] == 0.9).all()
    assert (table.loc[table.dna_source == "predicted", "dna_humor"] == 0.4).all()
    assert (table["pred_humor"] == 0.4).all() and set(table["model_version"]) == {"v-test"}


def test_no_labels_means_all_predicted() -> None:
    catalog = pd.DataFrame({"movieId": [5, 6]})
    table = cd.build_catalog_dna(catalog, np.full((2, 12), 0.3), None, TARGETS, "v")
    assert (table["dna_source"] == "predicted").all()
    partial = pd.DataFrame({"movieId": [5], **{t: [np.nan if t == "humor" else 0.5] for t in TARGETS}})
    table = cd.build_catalog_dna(catalog, np.full((2, 12), 0.3), partial, TARGETS, "v")
    assert (table["dna_source"] == "predicted").all()  # incomplete labels never mix with predictions
    with pytest.raises(ValueError, match="shape"):
        cd.build_catalog_dna(catalog, np.zeros((3, 12)), None, TARGETS, "v")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda t: t.drop(columns="dna_source"), "differ from the contract"),
        (lambda t: pd.concat([t, t.head(1)]), "more than once"),
        (lambda t: t.assign(dna_energy=1.5), r"\[0, 1\]"),
        (lambda t: t.assign(dna_source="guess"), "dna_source"),
        (lambda t: t.assign(pred_energy=0.1), "equal to pred_"),
        (lambda t: t.assign(model_version=["a", "b", "c", "d"]), "one model version"),
    ],
)
def test_validation_catches_contract_breaks(mutate, message) -> None:
    with pytest.raises(DataValidationError, match=message):
        cd.validate_catalog_dna(mutate(_table()), TARGETS)


def _inputs(tmp_path: Path, ids: list[int], index_ids: list[int]) -> tuple[Path, Path, Path]:
    catalog = tmp_path / "catalog.parquet"
    pd.DataFrame({"movieId": ids, "overview": ["x"] * len(ids)}).to_parquet(catalog)
    emb = tmp_path / "emb.npy"
    np.save(emb, np.arange(len(index_ids) * 2, dtype=np.float32).reshape(-1, 2))
    index = tmp_path / "index.parquet"
    pd.DataFrame({"row": range(len(index_ids)), "movieId": index_ids, "encoder": "enc"}).to_parquet(index)
    return catalog, emb, index


def test_inputs_are_aligned_and_missing_vectors_dropped(tmp_path) -> None:
    catalog, emb, index = _inputs(tmp_path, [10, 20, 30], [30, 10])
    inputs = cd.load_inputs(catalog, emb, index)
    assert inputs.catalog["movieId"].tolist() == [10, 30] and inputs.dropped_no_embedding == 1
    np.testing.assert_array_equal(inputs.embeddings, [[2, 3], [0, 1]])
    assert inputs.encoder == "enc"
    with pytest.raises(DataValidationError, match="no embedding"):
        cd.aligned_embeddings(emb, index, np.array([10, 99]))


def test_input_errors(tmp_path) -> None:
    catalog, emb, index = _inputs(tmp_path, [1, 1], [1])
    with pytest.raises(DataValidationError, match="more than once"):
        cd.load_inputs(catalog, emb, index)
    pd.DataFrame({"id": [1]}).to_parquet(catalog)
    with pytest.raises(DataValidationError, match="no movieId"):
        cd.load_inputs(catalog, emb, index)
    np.save(emb, np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(DataValidationError, match="rows"):
        cd.aligned_embeddings(emb, index, np.array([1]))
    pd.DataFrame({"row": [0, 1, 2], "movieId": [1, 1, 2]}).to_parquet(index)
    with pytest.raises(DataValidationError, match="more than once"):
        cd.aligned_embeddings(emb, index, np.array([1]))


@pytest.fixture
def bundle(cfg, tmp_path) -> tuple[Path, object]:
    prep = prepare(cfg, skip_hash_check=True, create_split=True)
    model, _ = fit_model("mlp", cfg.ci["params"], prep, cfg.random_seed)
    gate = validation_gate({"mae": 0.1, "r2": 0.5}, {"mae": 0.2}, cfg.gate)
    card = build_model_card(
        model=model,
        stage="ci-candidate",
        data_version={},
        split_hash=prep.split.split_hash,
        metrics={},
        gate_cfg=cfg.gate,
        validation_gate_result=gate,
        extra={"targets": cfg.targets},
    )
    return save_bundle(tmp_path / "bundle", model, prep.builder, card), prep


def test_predict_catalog_on_fixture_bundle(cfg, bundle) -> None:
    bundle_dir, prep = bundle
    processed = cfg.paths.processed_dir
    inputs = cd.load_inputs(
        processed / cfg.data["catalog_file"],
        processed / cfg.data["embeddings_file"],
        processed / cfg.data["embedding_index_file"],
    )
    labels = pd.read_parquet(processed / cfg.data["labels_file"])
    some = labels[labels["movieId"].isin(inputs.catalog["movieId"].head(50))]
    table = cd.predict_catalog(bundle_dir, inputs, some, "v-fixture")
    assert len(table) == len(inputs.catalog) and (table["dna_source"] == "label").sum() == len(some)
    model_pred = cd.load_bundle(bundle_dir)[0].predict(
        cd.load_bundle(bundle_dir)[1].transform(inputs.catalog, inputs.embeddings)
    )
    np.testing.assert_allclose(table[[f"pred_{t}" for t in cfg.targets]].to_numpy(), model_pred)
    assert cd.bundle_version(bundle_dir) is None
    (bundle_dir / "manifest.json").write_text(json.dumps({"version": "v-manifest"}))
    assert cd.predict_catalog(bundle_dir, inputs, None)["model_version"].iloc[0] == "v-manifest"


def test_encoder_guard(tmp_path) -> None:
    assert cd.check_encoder(tmp_path, "frozen") is None
    (tmp_path / "encoder.json").write_text(json.dumps({"name": "ft", "finetuned": True}))
    assert cd.check_encoder(tmp_path, "ft")["name"] == "ft"
    with pytest.raises(DataValidationError, match="re-encode"):
        cd.check_encoder(tmp_path, "frozen")


def test_publish_verifies_and_writes_pointer(tmp_path) -> None:
    backend = LocalBackend(tmp_path / "registry")
    path = tmp_path / "dna.parquet"
    digest = cd.write_catalog_dna(_table(), path)
    assert cd.read_pointer(backend) is None
    result = cd.publish(backend, path, "v-test", 4)
    pointer = cd.read_pointer(backend)
    assert (
        set(cd.POINTER_KEYS) <= set(pointer)
        and pointer["sha256"] == digest == result["verified_download_sha256"]
    )
    assert pointer["path"] == "catalog/catalog_dna_v-test.parquet" and pointer["n_movies"] == 4
    stored = tmp_path / "registry" / "bucket" / pointer["path"]
    assert sha256_file(stored) == digest

    class Corrupting(LocalBackend):
        def download_file(self, key: str, dest: Path) -> Path:
            out = super().download_file(key, dest)
            out.write_bytes(b"corrupt")
            return out

    with pytest.raises(RegistryError, match="SHA-256"):
        cd.publish(Corrupting(tmp_path / "bad"), path, "v-test", 4)
    with pytest.raises(RegistryError, match="not found"):
        backend.download_file("catalog/missing.parquet", tmp_path / "x")


def test_cli_with_bundle_and_dry_run_publish(cfg, tree, bundle, tmp_path, capsys) -> None:
    bundle_dir, _ = bundle
    out = tmp_path / "out" / "dna.parquet"
    code = main(
        [
            "predict-catalog",
            "--config",
            str(tree["config"]),
            "--bundle",
            str(bundle_dir),
            "--version",
            "v-cli",
            "--out",
            str(out),
            "--publish",
            "--dry-run",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == EXIT_OK
    result = json.loads(capsys.readouterr().out)
    assert (
        result["model_version"] == "v-cli" and result["n_label"] + result["n_predicted"] == result["n_movies"]
    )
    assert result["published"]["sha256"] == sha256_file(out)
    pointer = json.loads(
        (cfg.root / "artifacts" / "registry-dry-run" / "bucket" / "catalog" / "current.json").read_text()
    )
    assert pointer["model_version"] == "v-cli"


def test_cli_uses_registry_champion(cfg, tree, tmp_path, capsys) -> None:
    from vibespace_model.ci_run import main as ci_main  # noqa: F401  (import check only)

    code = main(
        [
            "ci-run",
            "--config",
            str(tree["config"]),
            "--skip-hash-check",
            "--dry-run",
            "--out",
            str(tmp_path / "ci"),
            "--log-level",
            "WARNING",
        ]
    )
    assert code == EXIT_OK
    capsys.readouterr()
    state = json.loads((tmp_path / "ci" / "state.json").read_text())
    assert (
        main(["predict-catalog", "--config", str(tree["config"]), "--dry-run", "--log-level", "WARNING"]) == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["model_version"] == state["champion_after"]["version"]
    assert Path(result["out"]).is_file()


def test_cli_without_champion_fails(tree) -> None:
    assert (
        main(["predict-catalog", "--config", str(tree["config"]), "--dry-run", "--log-level", "ERROR"]) == 3
    )
