# Movie signals: complexity keyword signal (contract D1)

`data/processed/catalog_full/movie_signals.parquet` gives every full-catalog movie a **keyword-based complexity
score**. It complements the Movie DNA `complexity` dimension (mapping v1, built from Tag Genome tags), which
separates mind-bending films poorly (genre AUC ~0.59) and exists only for the 13,816 genome movies. The signal
uses TMDB keywords, which exist for ~78% of the 61,404 catalog movies. Fully offline: the DVC stage
`build_movie_signals` only reads the catalog, the DNA labels and `configs/complexity_keywords.yaml`.

## Output schema

| Column | Type | Meaning |
|---|---|---|
| `movieId` | int64 | MovieLens id, one row per catalog movie |
| `complexity_kw_score` | float64, 0-1 | saturating keyword evidence plus a small genre prior (below) |
| `complexity_keywords` | list[str] | matched positive keywords, highest weight first |
| `mindbend_flag` | bool | `complexity_kw_score >= 0.6` **and** at least 2 matched keywords |
| `signals_version` | str | `version` of the keyword file (`1.0`) |

## How the keywords were chosen

Lift on ~45 hand-picked films alone is noisy: keywords such as "wealthy man", "bomber" or "storm" happen to sit
on two complex films and on no simple one. Each keyword therefore has to pass **two independent sources**:

1. **Curated films** (lists in `scripts/movie_signals.py`, resolved to `movieId`s in the YAML): 45 clearly
   complex / mind-bending films (Inception, Memento, Interstellar, Primer, Arrival, The Prestige, Shutter Island,
   Donnie Darko, Eternal Sunshine of the Spotless Mind, Mulholland Drive, Predestination, Coherence, Fight Club,
   The Matrix, Synecdoche New York, Enemy, Paprika, Stalker, ...) and 45 clearly simple films (Home Alone, Paul
   Blart, Grown Ups, Legally Blonde, Elf, Step Brothers, The Hangover, Rush Hour, Notting Hill, Shrek, ...).
   Tenet is not in the catalog. A **positive** keyword must appear in >= 2 curated complex films and in no curated
   simple film.
2. **Tag Genome complexity label** (`movie_dna_labels.parquet`, 13,666 genome movies with keywords): "high" =
   label >= its 85th percentile, "low" = label <= its median. The keyword must appear in >= 5 high movies with
   lift `P(k | high) / P(k | low) >= 4` (add-one smoothing on the low count).

Weight: `w = 0.4 + 0.6 * min(1, ln(lift) / ln(20))`, damped by `min(1, 0.7 + 0.1 * n_curated)` so keywords seen
in only two curated films count less. **Negative** keywords mirror the rule: >= 2 curated simple films, no complex
film, >= 20 low genome movies, lift >= 4 towards low; weight `0.3 + 0.5 * min(1, ln(lift) / ln(20))`.

Manual review removed only time-period tags (`^\d{2,4}s$`, e.g. "2000s") and one plot-incidental keyword
("violent husband"); both rules are parameters in the YAML (`method.params`).

Result (v1.0): 57 positive keywords (e.g. nonlinear timeline, existentialism, philosophy, surreal, memory,
loss of sense of reality, psychological thriller, parallel world, time loop, false memory, split personality),
and 12 negative ones (holiday, christmas, romcom, slapstick comedy, pets, buddy cop, ...).

## Score

```
E     = sum(weights of matched positive keywords) - sum(weights of matched negative keywords), floored at 0
prior = min(0.12, 0.06 * mystery + 0.06 * science_fiction + 0.04 * thriller)
score = prior + (1 - prior) * (1 - exp(-E / 0.9))
```

One strong keyword gives ~0.67, two give ~0.9; the prior alone never exceeds 0.12, so a genre never makes a film
"complex" on its own. All constants live in `scoring` in the YAML.

## Validation (stage gates)

The stage fails when the Great Expectations suite `movie_signals` fails, when the genre AUC
(`complexity_kw_score`, Mystery or Science Fiction vs the rest) is below **0.70**, or when the curated films are
separated with less than **90%** accuracy at threshold 0.5. It also reports, without gating, the
leave-one-out curated accuracy (each film removed from the derivation before it is scored), the genre AUC of the
keywords alone, and the correlation with the genome complexity label. Results: `reports/movie_signals_report.md`
and `data/metrics/movie_signals/metrics.json`.

Read the genre AUC with care: most of it comes from the genre prior. The keywords alone give ~0.57 because they
target *mind-bending* films, a small subset of Mystery/Sci-Fi; their value is precision at the top of the
ranking (curated accuracy, `mindbend_flag`), not recall over a whole genre.

## Re-deriving

```bash
cd Data-Pipeline
CATALOG=full .venv/bin/python -m scripts.movie_signals derive          # rewrites configs/complexity_keywords.yaml
PATH=$PWD/.venv/bin:$PATH .venv/bin/dvc repro build_movie_signals      # rebuilds, validates and reports
```

Change the curated lists or `DeriveParams` in `scripts/movie_signals.py`, re-derive, bump `--version`, and commit
the YAML with `dvc.lock`.

## Loading (Parts B and C)

```python
import pandas as pd

signals = pd.read_parquet("Data-Pipeline/data/processed/catalog_full/movie_signals.parquet")
score = dict(zip(signals.movieId, signals.complexity_kw_score))  # default 0.0 for unknown movies
```
