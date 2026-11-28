# Loan default — baseline comparison and threshold recommendation

- seed: 42   split: 60/20/20 stratified   rows: 20000
- cost matrix: FP = Rs 2,000, FN = Rs 50,000 (fixed)

## Comparison table (validation split)

| variant | precision@0.5 | recall@0.5 | avg precision | Brier | ECE | recommended threshold | FP | FN | total cost |
|---|---|---|---|---|---|---|---|---|---|
| standard | 0.5 | 0.131148 | 0.295888 | 0.024734 | 0.005005 | 0.03 | 642 | 35 | Rs 3,034,000 |
| class-weighted | 0.12769 | 0.729508 | 0.294373 | 0.126883 | 0.251672 | 0.5 | 608 | 33 | Rs 2,866,000 |

## Recommendation

- **class-weighted at threshold 0.5 — expected cost Rs 2,866,000 on validation.**
- Saves Rs 168,000 vs the other variant at its own optimal threshold.
- Every candidate threshold's cost is in reports/threshold_selection.json.

## Selection provenance (AC-1)

- Threshold selected on **val** (4000 rows) only; `loan_default.threshold`
  refuses `--split test` with exit 3 before reading any file.
- The test split was never loaded during selection; final test evaluation
  happens only after this recommendation is frozen.
- 0.5 was not assumed: winner came from the 0.01..0.99 cost sweep.

## Calibration (AC-2)

- Separate artifact: `reports/calibration.md` (standard ECE 0.005005 vs class-weighted ECE 0.251672).
- Class weighting clearly distorts probabilities; the recommended variant's raw
  scores should not be read as default probabilities without recalibration.

## Determinism (AC-3)

- Pipeline executed twice from seed 42; outputs compared: **identical**
- result fingerprint (sha256 of canonical json): b092593d1379628b2ddf9128381a717f0b5a0849a05278f97676e7e6efe94bf0
