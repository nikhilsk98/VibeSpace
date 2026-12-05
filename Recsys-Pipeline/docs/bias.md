# Bias and exposure checks (step 5.4)

Both models are checked on the validation queries after training (`vibespace_recsys.bias`, called from
`pipeline.py`); the generated report of the champion run is
[`reports/bias/bias_report.md`](../reports/bias/bias_report.md). MovieLens holds no demographics, so the
user groups come from behaviour (history length) and taste (share of non-English likes).

## What is measured

| Check | Definition | Gated |
|---|---|---|
| Popularity exposure | share of top-10 slots taken by long-tail movies (bottom 80% by train-period likes) vs their catalog share (80%) | reported |
| Language exposure | share of top-10 slots taken by non-English movies vs their catalog share | reported |
| History fairness | NDCG@10 of `light` vs `heavy` users (terciles of train-period interactions); smaller / larger ≥ 0.8 | yes |
| Language fairness | NDCG@10 of `english` vs `international` users (≥ 20% of train likes non-English); smaller / larger ≥ 0.8 | yes |

Groups with fewer than 100 queries are reported but not gated. For the two-tower model NDCG@10 is computed
on the full top-10 retrieval; for the ranker on the re-ranked candidates.

**Mitigation rule.** When a fairness gate fails, a popularity penalty is tried
(two-tower: `score − λ · popularity percentile`; ranker: per-request z-scored score `− 4λ · popularity
percentile`) for λ ∈ {0.02, 0.05, 0.1}. A λ is adopted only if the gate then passes and accuracy (Recall@100
or NDCG@10) drops by at most 2%. The sweep is always run and reported so the trade-off is visible.

## Results (champion run, validation)

| Model | Light / heavy ratio | English / international ratio | Long-tail top-10 share (catalog 80%) | Non-English top-10 share (catalog 17.1%) | Gate |
|---|---|---|---|---|---|
| Two-tower | 0.824 (light 0.131, heavy 0.108) | 0.811 (0.112 vs 0.091; 1,791 international users) | 1.8% | 4.8% | pass |
| Ranker | 0.889 (light 0.195, heavy 0.173) | 0.887 (0.174 vs 0.154; 320 international users) | 1.2% | 4.3% | pass |

Popularity-penalty trade-off (no mitigation was needed, none adopted):

| λ | Two-tower Recall@100 (loss) | Long-tail share | Non-English share | Light/heavy | Ranker NDCG@10 (loss) | Long-tail share |
|---|---|---|---|---|---|---|
| 0 | 0.4622 | 1.8% | 4.8% | 0.824 | 0.1724 | 1.2% |
| 0.02 | 0.4601 (0.4%) | 2.7% | 5.0% | 0.808 | 0.1723 (0.1%) | 1.3% |
| 0.05 | 0.4552 (1.5%) | 5.5% | 5.3% | 0.762 | 0.1721 (0.2%) | 1.4% |
| 0.1 | 0.4363 (5.6%) | 17.0% | 6.5% | 0.580 | 0.1715 (0.5%) | 1.6% |

## Findings

* **Both fairness gates pass**, the two-tower model with little margin (0.811 and 0.824). Heavy users are
  harder: they have seen most popular films, and their held-out likes are spread over more of the catalog.
  Medium users score lowest of the three history groups for both models; that is not gated.
* **Exposure is strongly popularity-biased.** Long-tail movies (80% of the catalog) fill under 2% of top-10
  slots, even though logQ correction is used. That is a property of MovieLens likes: held-out likes are
  concentrated on popular films, so accuracy rewards popularity. Non-English films (17% of the catalog) fill
  about 5% of slots.
* **The penalty trades accuracy for exposure and worsens fairness:** at λ = 0.05 the two-tower model shows
  three times more long-tail movies for 1.5% less recall, but the light/heavy ratio falls to 0.762 (below the
  gate). Because the gates pass without it, no penalty is adopted.
* **Recommendation for the product:** exposure is better handled after ranking, in the MMR diversity step
  (λ = 0.7) and with the mood target, than by changing the trained scores. Online, track the long-tail share
  of shown cards alongside cards-until-match.
