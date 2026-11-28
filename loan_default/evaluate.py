"""Validation metrics for both trained variants (FR-3).

Reads ONLY data/splits/val.csv (NFR-2). Discrimination and calibration numbers
are printed as one table for the decision stage; threshold SELECTION happens in
loan_default.threshold, never here and never on test.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_score, recall_score)

VAL_CSV = Path("data/splits/val.csv")
TARGET = "default"
VARIANTS = ["standard", "class-weighted"]
METRICS = ["precision", "recall", "average_precision", "brier"]
THRESHOLD = 0.5


def evaluate_variant(variant: str, df: pd.DataFrame, threshold: float) -> dict:
    model = joblib.load(f"models/{variant}.joblib")
    features = df.drop(columns=["applicant_id", TARGET])
    proba = model.predict_proba(features)[:, 1]
    y = df[TARGET]
    pred = (proba >= threshold).astype(int)
    return {
        "variant": variant,
        "threshold": threshold,
        "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "average_precision": round(float(average_precision_score(y, proba)), 6),
        "brier": round(float(brier_score_loss(y, proba)), 6),
        "val_rows": int(len(y)),
        "val_positives": int(y.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loan_default.evaluate")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--metrics", nargs="+", default=METRICS, choices=METRICS)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args(argv)

    if args.split == "test":
        print("refused: metrics for decisions must come from val, not test", file=sys.stderr)
        return 3

    df = pd.read_csv(VAL_CSV)
    results = [evaluate_variant(v, df, args.threshold) for v in VARIANTS]

    header = f"{'variant':<16}" + "".join(f"{m:>20}" for m in args.metrics)
    print(header)
    for row in results:
        print(f"{row['variant']:<16}" + "".join(f"{row[m]:>20}" for m in args.metrics))
    print(f"split=val rows={results[0]['val_rows']} positives={results[0]['val_positives']} "
          f"threshold_for_precision_recall={args.threshold}")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/val_metrics.json").write_text(
        json.dumps({"split": "val", "threshold": args.threshold, "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
