# Bias and exposure report (validation)

## Two-tower retrieval

| Grouping | Group | Queries | NDCG@10 |
|---|---|---|---|
| history_group | heavy | 9,829 | 0.1080 |
| history_group | light | 9,849 | 0.1311 |
| history_group | medium | 9,736 | 0.0919 |
| language_group | english | 27,623 | 0.1117 |
| language_group | international | 1,791 | 0.0906 |

- history_group: light vs heavy ratio 0.824 (pass)
- language_group: english vs international ratio 0.811 (pass)

Exposure: long-tail movies (bottom 80% by popularity) are 80.0% of the catalog and 1.8% of top-10 slots; non-English movies are 17.1% of the catalog and 4.8% of top-10 slots.

Popularity-penalty trade-off:

| λ | Accuracy | Accuracy loss | Long-tail top-10 share | Non-English top-10 share | History ratio | Language ratio |
|---|---|---|---|---|---|---|
| 0.0 | 0.4622 | 0.0% | 1.8% | 4.8% | 0.824 | 0.811 |
| 0.02 | 0.4601 | 0.4% | 2.7% | 5.0% | 0.808 | 0.800 |
| 0.05 | 0.4552 | 1.5% | 5.5% | 5.3% | 0.762 | 0.774 |
| 0.1 | 0.4363 | 5.6% | 17.0% | 6.5% | 0.580 | 0.681 |

Mitigation needed: no; adopted: none.

## LightGBM ranker

| Grouping | Group | Queries | NDCG@10 |
|---|---|---|---|
| history_group | heavy | 1,700 | 0.1734 |
| history_group | light | 1,611 | 0.1951 |
| history_group | medium | 1,770 | 0.1508 |
| language_group | english | 4,761 | 0.1737 |
| language_group | international | 320 | 0.1540 |

- history_group: light vs heavy ratio 0.889 (pass)
- language_group: english vs international ratio 0.887 (pass)

Exposure: long-tail movies (bottom 80% by popularity) are 80.0% of the catalog and 1.2% of top-10 slots; non-English movies are 17.1% of the catalog and 4.3% of top-10 slots.

Popularity-penalty trade-off:

| λ | Accuracy | Accuracy loss | Long-tail top-10 share | Non-English top-10 share | History ratio | Language ratio |
|---|---|---|---|---|---|---|
| 0.0 | 0.1724 | 0.0% | 1.2% | 4.3% | 0.889 | 0.887 |
| 0.02 | 0.1723 | 0.1% | 1.3% | 4.3% | 0.887 | 0.889 |
| 0.05 | 0.1721 | 0.2% | 1.4% | 4.4% | 0.889 | 0.889 |
| 0.1 | 0.1715 | 0.5% | 1.6% | 4.4% | 0.883 | 0.884 |

Mitigation needed: no; adopted: none.
