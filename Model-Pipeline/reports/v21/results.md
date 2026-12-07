# Model 1 v2.1: results (same fixed split, seed 42)

Validation decides; test is reported. Range compression = prediction std / label std (1 = same
spread); calibration error = binned |mean prediction - mean label| (10 bins);
precision@50 = share of the top-50 predicted movies in the true top 20%; genre AUC = AUC of
the prediction for each dimension's reference genre (gap = |AUC(prediction) - AUC(label)|).

| model | val_mae | test_mae | val_spearman | test_spearman | val_range_compression | test_range_compression | test_calibration_error | test_precision_at_50 | test_genre_auc_pred | test_genre_auc_gap | adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe, frozen encoder | 0.1549 | 0.1560 | 0.7155 | 0.7089 | 0.8159 | 0.8117 | 0.0303 | 0.9283 | 0.8520 | 0.0837 | reference |
| champion recipe, fine-tuned encoder v2 | 0.1530 | 0.1546 | 0.7217 | 0.7125 | 0.8186 | 0.8175 | 0.0281 | 0.9367 | 0.8465 | 0.0782 | no |
| fine-tuned encoder v2, run 1 (head-MAE search) | 0.1660 | 0.1654 | 0.6711 | 0.6678 | 0.8263 | 0.8231 | 0.0444 | 0.9083 | 0.8144 | 0.0499 | no |

## Decisions

- **encoder-v2**: not adopted; validation gate passed; bias gate passed; validation MAE gain +0.00189 (required >= 0.002)
- **calibration-v2**: not adopted; no candidate lowered the calibration error with MAE within tolerance without making range compression worse (cross-fitted on validation); best calibration-error candidate ignoring range compression: {'method': 'spline', 'strength': 0.5, 'scope': 'all', 'dimensions': None} (CV calibration error 0.0146, range compression 0.769 vs 0.816)

## Calibration v2 on test

Compressed dimensions on validation (< 0.8): intensity, hopefulness, complexity, inspiration

| map | MAE | calibration error | precision@50 | range compression |
|---|---|---|---|---|
| best ignoring range (informational): spline(strength=0.5, dims=12) | 0.15603 → 0.15674 | 0.0303 → 0.0190 | 0.9283 → 0.9283 | 0.812 → 0.765 |

## Validation MAE per dimension

| model | energy | intensity | pace | humor | darkness | hopefulness | emotional_intensity | romance | suspense | complexity | realism | inspiration |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe, frozen encoder | 0.1429 | 0.1638 | 0.1539 | 0.1389 | 0.1491 | 0.1652 | 0.1557 | 0.1670 | 0.1330 | 0.1641 | 0.1448 | 0.1802 |
| champion recipe, fine-tuned encoder v2 | 0.1401 | 0.1604 | 0.1517 | 0.1387 | 0.1465 | 0.1656 | 0.1539 | 0.1639 | 0.1312 | 0.1617 | 0.1441 | 0.1781 |
| fine-tuned encoder v2, run 1 (head-MAE search) | 0.1532 | 0.1766 | 0.1670 | 0.1466 | 0.1660 | 0.1874 | 0.1622 | 0.1738 | 0.1440 | 0.1767 | 0.1502 | 0.1889 |

## Validation range compression per dimension

| model | energy | intensity | pace | humor | darkness | hopefulness | emotional_intensity | romance | suspense | complexity | realism | inspiration |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe, frozen encoder | 0.858 | 0.787 | 0.828 | 0.859 | 0.828 | 0.782 | 0.811 | 0.803 | 0.850 | 0.777 | 0.852 | 0.757 |
| champion recipe, fine-tuned encoder v2 | 0.867 | 0.792 | 0.842 | 0.862 | 0.834 | 0.766 | 0.812 | 0.805 | 0.848 | 0.796 | 0.846 | 0.754 |
| fine-tuned encoder v2, run 1 (head-MAE search) | 0.847 | 0.816 | 0.839 | 0.849 | 0.852 | 0.801 | 0.814 | 0.816 | 0.848 | 0.812 | 0.847 | 0.771 |
