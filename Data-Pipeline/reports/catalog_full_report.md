# Full catalog report

The full catalog has **61,404 movies**: 13,666 Tag Genome movies with Movie DNA labels (the Model 1 catalog, unchanged) and 47,738 further MovieLens movies from TMDB stage `rest`, cleaned with the same rules as `clean.py`.

## Acquisition and join

- TMDB `rest` stage: 48,499 TMDB ids requested; 47,772 with details, 727 not found at TMDB, 0 failed; 94 movies have no TMDB id in `links.csv`.
- Join: 61,423 of 62,423 MovieLens movies matched (match rate 98.40%); quarantined: no TMDB id 107, duplicate TMDB id 34, missing at TMDB 859.
- Clean: quarantined {'adult_content': 19}; flags {'flag_invalid_year': 0, 'flag_missing_overview': 98, 'flag_missing_runtime': 306, 'flag_missing_year': 12, 'flag_runtime_outlier': 22, 'flag_short_overview': 73, 'flag_unknown_language': 105, 'flag_year_mismatch': 305}.
- Genome rows: all 13,666 identical to `movies_clean.parquet` except the catalog-relative `popularity_bucket` ({'popularity_bucket': 10550} changed).
- Plot embeddings: 61,306 × 384 (sentence-transformers/all-MiniLM-L6-v2); 98 movies without an overview have no vector; the 13,666 genome vectors are identical to `plot_embeddings.npy` (max abs difference 0).

## Validation

Great Expectations: all suites passed (88 of 88 expectations in 3 suites). Anomalies: 0 critical, 0 warning, 4 info.

## Drift versus the genome catalog

Population stability index of each slice (genome catalog → full catalog); larger means the new movies are distributed differently. This shift is expected: the `rest` stage adds the movies the Tag Genome under-covers.

| slice | PSI |
|---|---|
| era | 0.103 |
| language_group | 0.204 |
| popularity_bucket | 0.000 |
| primary_genre | 0.085 |

## Representation (bias slicing)

Movies, share of the catalog and Movie DNA label coverage per slice, with the genome catalog for comparison. `popularity_bucket` is relative to each catalog (vote-count rank), so its shares are similar by construction; its label coverage shows that DNA labels concentrate on popular films.

### language_group

| language_group | movies | share | dna_label_coverage | genome_movies | genome_share |
|---|---|---|---|---|---|
| english | 39378 | 0.641 | 0.288 | 11325 | 0.829 |
| other_international | 20370 | 0.332 | 0.111 | 2252 | 0.165 |
| hindi | 881 | 0.014 | 0.086 | 76 | 0.006 |
| indian_regional | 670 | 0.011 | 0.013 | 9 | 0.001 |
| unknown | 105 | 0.002 | 0.038 | 4 | 0.000 |

### era

| era | movies | share | dna_label_coverage | genome_movies | genome_share |
|---|---|---|---|---|---|
| 2000_plus | 32850 | 0.535 | 0.209 | 6854 | 0.502 |
| pre_1980 | 16900 | 0.275 | 0.148 | 2505 | 0.183 |
| 1980_1999 | 11642 | 0.190 | 0.370 | 4307 | 0.315 |
| unknown | 12 | 0.000 | 0.000 | 0 | 0.000 |

### popularity_bucket

| popularity_bucket | movies | share | dna_label_coverage | genome_movies | genome_share |
|---|---|---|---|---|---|
| low | 24724 | 0.403 | 0.015 | 5462 | 0.400 |
| mid | 24412 | 0.398 | 0.160 | 5471 | 0.400 |
| high | 12268 | 0.200 | 0.765 | 2733 | 0.200 |

## Use

Rows without DNA labels get predicted DNA from Model 1 (catalog DNA, contract C2). Schemas, guarantees and loading code: `docs/data_contract.md`.
