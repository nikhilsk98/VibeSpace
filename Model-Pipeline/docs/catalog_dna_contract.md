# Contract C2: Model 1 bundle and full-catalog Movie DNA

Produced by Model-Pipeline (Phase 4 Part 2); consumed by the Backend API v2 and the frontend release
(Parts 4 and 5). Owner: VibeSpace team.

## 1. Model bundle (Artifact Registry `vibespace-models`, package `movie-dna`)

Unchanged v1.0 format (`<version>.tar.gz` + `.sha256`; `model/`, `features.json`, `model_card.json`,
`metrics.json`, `bias_summary.json`, `split.json`, `data_version.json`, `manifest.json`,
`checksums.sha256`), with two **optional** v1.1 additions:

| Member | When | Content |
|---|---|---|
| `model/calibrator.pkl` | calibration adopted (`calibration.enabled`) | per-dimension isotonic thresholds; SHA-256 in `model/params.json` → `calibrator.sha256` and in `checksums.sha256` |
| `encoder.json` | fine-tuned plot encoder adopted | `{name, version, finetuned, artifact}`; `artifact` = package `plot-encoder` version |

Every v1.1 model card also carries `encoder` (`{name, version, finetuned, artifact}`) and `calibration`
(`{enabled, ...}`). **Backward compatible:** bundles without these members load and predict exactly as
before, and `vibespace_model.models.load_model` applies a calibrator automatically when one is present, so
serving code that loads models through `vibespace_model` needs no change.

**Status (v1.1):** neither addition is active. Calibration was not adopted (MAE +0.00255 > 0.002, see
`docs/calibration.md`) and the fine-tuned encoder was not adopted (validation MAE gain +0.00092 < 0.002, see
`docs/model_v1_1.md`), so no `calibrator.pkl`, no `encoder.json` and no `plot-encoder` package exist; every
consumer keeps encoding plots with the frozen `sentence-transformers/all-MiniLM-L6-v2` (L2-normalised mean
pooling, max 256 tokens), exactly as `Data-Pipeline/scripts/encode_plots.py` does.

## 2. Catalog DNA (bucket `gs://vibespace-model-registry-nsk`)

```
catalog/catalog_dna_<model_version>.parquet
catalog/current.json
```

### Parquet schema (one row per catalog movie that has a plot embedding)

| Column | Type | Meaning |
|---|---|---|
| `movieId` | int64 | MovieLens id, unique |
| `dna_energy` … `dna_inspiration` (12) | float64 in [0, 1] | **final** score: the Tag Genome label when the movie has DNA labels, otherwise the model prediction (calibrated if the bundle has a calibrator) |
| `pred_energy` … `pred_inspiration` (12) | float64 in [0, 1] | always the model prediction |
| `dna_source` | string | `label` or `predicted` |
| `model_version` | string | registry version of the bundle behind `pred_*` (one value per file) |

Column order is exactly: `movieId`, the 12 `dna_*` in DNA order (`energy, intensity, pace, humor, darkness,
hopefulness, emotional_intensity, romance, suspense, complexity, realism, inspiration`), the 12 `pred_*` in
the same order, `dna_source`, `model_version`. `validate_catalog_dna` enforces the schema, uniqueness, the
[0, 1] range, and `dna_* == pred_*` for every `predicted` row before a file is written. A movie counts as
labelled only when all 12 labels are present.

### Pointer `catalog/current.json`

```json
{
  "path": "catalog/catalog_dna_<model_version>.parquet",
  "model_version": "<model_version>",
  "n_movies": 13666,
  "sha256": "<hex SHA-256 of the parquet file>",
  "created_at": "<UTC ISO 8601>"
}
```

Consumers read the pointer, download `path`, and must check `sha256` before use. `publish` uploads the
parquet first, downloads it again and compares the SHA-256, and only then rewrites the pointer, so the pointer
never names a missing or corrupt file. The bucket keeps noncurrent versions for 30 days.

### Current artifact

| Field | Value |
|---|---|
| path | `catalog/catalog_dna_v20261123-005112-62822a4.parquet` |
| model_version | `v20261123-005112-62822a4` (current champion, frozen encoder, no calibrator) |
| n_movies | 13,666 (genome-stage catalog `movies_clean.parquet`; all 13,666 labelled, so `dna_source = label` for every row) |
| sha256 | `6766669a82aef6578b85df81ca36d8ba7fe5ca52e3b8bb87d417cc570fbf1a3d` (verified by re-download) |
| created_at | 2026-12-05T03:39:00+00:00 |

## 3. Producing it

```bash
cd Model-Pipeline
# genome catalog (defaults from configs/model_config.yaml) with the champion from the registry
.venv/bin/python -m vibespace_model.cli predict-catalog --publish

# full catalog (contract C1, once Part 1 is merged and `dvc pull` has fetched catalog_full/)
FULL=../Data-Pipeline/data/processed/catalog_full
.venv/bin/python -m vibespace_model.cli predict-catalog \
  --catalog $FULL/movies_catalog.parquet \
  --embeddings $FULL/plot_embeddings.npy \
  --index $FULL/plot_embeddings_index.parquet \
  --publish
```

Options: `--bundle <dir>` (a saved or unpacked bundle instead of the champion), `--version <v>` (registry
version to pull, or the label for `--bundle`), `--labels <parquet>` (default: `movie_dna_labels.parquet`),
`--out <parquet>` (default: `artifacts/catalog/catalog_dna_<version>.parquet`), `--dry-run` (local registry
folder `artifacts/registry-dry-run/` instead of GCP; add `--champion-source local` to use that folder's own
champion). Movies of the catalog without a plot embedding are left out and counted
(`dropped_no_embedding`), never zero-filled.

**Automation:** `.github/workflows/model-train.yml` runs `predict-catalog --publish` right after the promote
step whenever the run's event is `promoted` (new champion), on the full catalog when
`Data-Pipeline/data/processed/catalog_full/movies_catalog.parquet` is present, otherwise on the genome
catalog. After Part 1 (C1) is merged, add the three `catalog_full/` files to that workflow's `dvc pull` step
so CI publishes full-catalog DNA.
