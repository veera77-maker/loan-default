# Product specification — Loan default

> Status: draft. A coding agent must not implement product code until this specification is approved through Genesis.

## Problem

A fintech lender must decide which applicants will default on a loan. Mistakes are not symmetric: a false positive costs Rs 2,000 (manual review of a good applicant who was wrongly flagged), a false negative costs Rs 50,000 (a defaulter who was approved). We need a Logistic Regression baseline whose operating threshold is chosen to minimize total expected business cost, not accuracy — and we need the evidence to defend that choice.

## Users

- Credit-risk analysts who read the comparison table and adopt the recommended threshold.
- The downstream approval workflow that consumes the model's probability scores.
- Engineers maintaining the training and evaluation pipeline.

## Functional requirements

- FR-1: Train a Logistic Regression classifier using standard binary cross-entropy (log loss) as the baseline.
- FR-2: Evaluate class imbalance and produce two trained variants: standard training and class-weighted training.
- FR-3: For each variant, report precision, recall, average precision, and Brier score on the validation set.
- FR-4: For each candidate threshold on the validation set, compute total expected business cost using FP = Rs 2,000 and FN = Rs 50,000.
- FR-5: Select the operating threshold that minimizes total expected business cost, using validation data only.
- FR-6: Report probability calibration separately from discrimination metrics, explicitly comparing standard vs class-weighted calibration.
- FR-7: Produce a single comparison table across variants and candidate thresholds, with a clear threshold recommendation.

## Non-functional requirements

- NFR-1: Every training run is reproducible: fixed random seed, and the class_weight setting and seed are logged with each run.
- NFR-2: Test-set isolation: the test split is never loaded by any threshold-selection or calibration-tuning code; it is touched only after the operating threshold is frozen.
- NFR-3: Trust boundary: borrower PII and financial data stay on the local machine and inside this repository; no external API or cloud transmission of raw applicant data.
- NFR-4: The full pipeline (train → evaluate → threshold sweep → report) runs on a single machine and completes unattended from one command.

## Constraints

- Cost matrix is fixed by the business: false positive = Rs 2,000, false negative = Rs 50,000; the goal is to minimize total operational + financial loss.
- Model family for this release: Logistic Regression only.
- Threshold must never be selected on the test set.
- 0.5 must never be assumed correct.

## Non-goals

- No model serving, API, or real-time decision endpoint in this release.
- No hyperparameter search beyond what the baseline needs, and no alternative model families (trees, boosting, neural nets).
- No model registry, monitoring, or drift detection.
- No automated approval decisions — the output is an analysis and recommendation for a human.

## Acceptance criteria

- AC-1: One command runs the full pipeline and emits a comparison table (standard vs class-weighted × candidate thresholds) including precision, recall, average precision, Brier score, and total expected business cost, plus a recommended threshold — and the log proves the recommended threshold was chosen on validation data, not test.
- AC-2: Calibration is reported in a section separate from discrimination metrics, showing the effect of class weighting on calibration.
- AC-3: Re-running the pipeline with the recorded seed reproduces identical metrics and the identical recommended threshold.

## Risks

- Class weighting usually improves recall/AP but degrades probability calibration — mitigation: report calibration per variant and, if needed, recommend threshold per variant rather than one global threshold.
- Threshold tuned on validation can overfit — mitigation: keep the candidate grid coarse and confirm final cost on the untouched test set only after freezing.
- Class imbalance may make minority-class support too small for a stable validation estimate — mitigation: stratified split, report support counts.

## Open questions

- Where is the dataset? No data file exists in the repository yet (path, format, and target column are unknown).
- Train/validation/test split proportions and random seed — proposal: 60/20/20, stratified, seed 42, pending approval.
