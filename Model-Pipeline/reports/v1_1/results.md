# Model 1 v1.1: results (same fixed split, seed 42)

Validation decides; test is reported. Range compression = prediction std / label std
(1 = no compression); calibration error = binned |mean prediction - mean label| (10 bins);
precision@50 = share of the top-50 predicted movies in the true top 20%; genre-AUC gap =
mean |AUC(prediction) - AUC(label)| for each dimension's reference genre.

| model | val_mae | test_mae | test_rmse | test_r2 | test_spearman | test_range_compression | test_calibration_error | test_precision_at_50 | test_genre_auc_gap | adopted |
|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe (tuned MLP, frozen encoder) | 0.1541 | 0.1563 | 0.2029 | 0.5005 | 0.7082 | 0.8133 | 0.0328 | 0.9350 | 0.0880 | reference |
| wider LightGBM search (best trial, retrained) | 0.1631 | 0.1640 | 0.2030 | 0.4998 | 0.6985 | 0.6677 | 0.0156 | 0.9017 | 0.1001 | no (MLP stays) |
| isotonic calibration | 0.1539 | 0.1589 | 0.2008 | 0.5109 | 0.7073 | 0.7286 | 0.0138 | 0.9300 | 0.0875 | no |
| fine-tuned plot encoder + tuned MLP | 0.1532 | 0.1550 | 0.2018 | 0.5059 | 0.7099 | 0.8207 | 0.0308 | 0.9433 | 0.0757 | no |
| genre dropout p=0.3 (tuned MLP) | 0.1549 | 0.1560 | 0.2024 | 0.5029 | 0.7089 | 0.8117 | 0.0303 | 0.9283 | 0.0837 | yes |

## Test MAE per dimension

| model | energy | intensity | pace | humor | darkness | hopefulness | emotional_intensity | romance | suspense | complexity | realism | inspiration |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe (tuned MLP, frozen encoder) | 0.1360 | 0.1662 | 0.1494 | 0.1410 | 0.1512 | 0.1674 | 0.1571 | 0.1760 | 0.1368 | 0.1708 | 0.1440 | 0.1798 |
| wider LightGBM search (best trial, retrained) | 0.1452 | 0.1739 | 0.1590 | 0.1429 | 0.1581 | 0.1808 | 0.1628 | 0.1800 | 0.1463 | 0.1779 | 0.1500 | 0.1905 |
| isotonic calibration | 0.1391 | 0.1678 | 0.1527 | 0.1429 | 0.1529 | 0.1705 | 0.1583 | 0.1794 | 0.1384 | 0.1722 | 0.1474 | 0.1847 |
| fine-tuned plot encoder + tuned MLP | 0.1346 | 0.1673 | 0.1498 | 0.1395 | 0.1507 | 0.1645 | 0.1556 | 0.1718 | 0.1372 | 0.1693 | 0.1414 | 0.1783 |
| genre dropout p=0.3 (tuned MLP) | 0.1354 | 0.1669 | 0.1492 | 0.1414 | 0.1500 | 0.1669 | 0.1561 | 0.1766 | 0.1355 | 0.1703 | 0.1433 | 0.1806 |

## Test range compression per dimension

| model | energy | intensity | pace | humor | darkness | hopefulness | emotional_intensity | romance | suspense | complexity | realism | inspiration |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe (tuned MLP, frozen encoder) | 0.871 | 0.806 | 0.830 | 0.849 | 0.833 | 0.785 | 0.803 | 0.762 | 0.847 | 0.782 | 0.852 | 0.740 |
| wider LightGBM search (best trial, retrained) | 0.745 | 0.635 | 0.704 | 0.741 | 0.687 | 0.583 | 0.677 | 0.637 | 0.718 | 0.627 | 0.724 | 0.535 |
| isotonic calibration | 0.782 | 0.730 | 0.742 | 0.780 | 0.762 | 0.689 | 0.723 | 0.654 | 0.808 | 0.719 | 0.749 | 0.605 |
| fine-tuned plot encoder + tuned MLP | 0.857 | 0.812 | 0.839 | 0.857 | 0.855 | 0.783 | 0.834 | 0.784 | 0.851 | 0.808 | 0.849 | 0.720 |
| genre dropout p=0.3 (tuned MLP) | 0.870 | 0.799 | 0.838 | 0.845 | 0.832 | 0.775 | 0.803 | 0.760 | 0.847 | 0.788 | 0.848 | 0.734 |
