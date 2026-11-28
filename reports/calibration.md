# Probability calibration (validation split)

Discrimination metrics live in `reports/val_metrics.json`; this report covers
probability reliability only. Class weighting distorts probabilities by design,
so each variant is judged here on its own.

- split: val (4000 rows, 122 positives)
- bins: 10 quantile bins

| variant | Brier | ECE |
|---|---|---|
| standard | 0.024734 | 0.005005 |
| class-weighted | 0.126883 | 0.251672 |

## Reliability per bin (mean predicted vs observed)

### standard

| bin mean p | observed rate |
|---|---|
| 0.0013 | 0.005 |
| 0.0025 | 0.0075 |
| 0.0037 | 0.0125 |
| 0.0051 | 0.0125 |
| 0.0069 | 0.0075 |
| 0.0093 | 0.0075 |
| 0.0128 | 0.015 |
| 0.0201 | 0.0175 |
| 0.0397 | 0.0375 |
| 0.1984 | 0.1825 |

### class-weighted

| bin mean p | observed rate |
|---|---|
| 0.0393 | 0.005 |
| 0.0725 | 0.01 |
| 0.1052 | 0.01 |
| 0.1391 | 0.015 |
| 0.1784 | 0.005 |
| 0.2256 | 0.005 |
| 0.2874 | 0.015 |
| 0.3845 | 0.0175 |
| 0.5575 | 0.045 |
| 0.8339 | 0.1775 |

