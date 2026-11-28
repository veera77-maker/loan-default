"""Probability calibration, reported separately from discrimination (FR-6, AC-2).

Reads ONLY data/splits/val.csv. Produces reports/calibration.md as a standalone
artifact so calibration is never mixed into the discrimination table.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

VAL_CSV = Path("data/splits/val.csv")
TARGET = "default"
VARIANTS = ["standard", "class-weighted"]


def calibration_stats(variant: str, df: pd.DataFrame, bins: int) -> dict:
    model = joblib.load(f"models/{variant}.joblib")
    features = df.drop(columns=["applicant_id", TARGET])
    proba = model.predict_proba(features)[:, 1]
    y = df[TARGET]
    # calibration_curve returns (prob_true, prob_pred): observed rate first.
    obs_rate, mean_pred = calibration_curve(y, proba, n_bins=bins, strategy="quantile")
    ece = float(sum(
        ((proba >= lo) & (proba < hi)).mean() * abs(p - r)
        for lo, hi, p, r in zip(
            [float(pd.Series(proba).quantile(i / bins)) for i in range(bins)],
            [float(pd.Series(proba).quantile((i + 1) / bins)) for i in range(bins)],
            mean_pred, obs_rate)
    ))
    return {
        "variant": variant,
        "brier": round(float(brier_score_loss(y, proba)), 6),
        "ece": round(ece, 6),
        "bins": [{"mean_predicted": round(float(p), 4), "observed_rate": round(float(r), 4)}
                 for p, r in zip(mean_pred, obs_rate)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loan_default.calibration")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--report", default="reports/calibration.md")
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args(argv)

    if args.split == "test":
        print("refused: calibration analysis must not consume the test split", file=sys.stderr)
        return 3

    df = pd.read_csv(VAL_CSV)
    stats = [calibration_stats(v, df, args.bins) for v in VARIANTS]

    lines = [
        "# Probability calibration (validation split)",
        "",
        "Discrimination metrics live in `reports/val_metrics.json`; this report covers",
        "probability reliability only. Class weighting distorts probabilities by design,",
        "so each variant is judged here on its own.",
        "",
        f"- split: val ({len(df)} rows, {int(df[TARGET].sum())} positives)",
        f"- bins: {args.bins} quantile bins",
        "",
        "| variant | Brier | ECE |",
        "|---|---|---|",
    ]
    for s in stats:
        lines.append(f"| {s['variant']} | {s['brier']} | {s['ece']} |")
    lines += ["", "## Reliability per bin (mean predicted vs observed)", ""]
    for s in stats:
        lines.append(f"### {s['variant']}")
        lines.append("")
        lines.append("| bin mean p | observed rate |")
        lines.append("|---|---|")
        for b in s["bins"]:
            lines.append(f"| {b['mean_predicted']} | {b['observed_rate']} |")
        lines.append("")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n")
    Path("reports/calibration.json").write_text(
        json.dumps({"split": "val", "results": stats}, indent=2) + "\n")

    for s in stats:
        print(f"{s['variant']:<16} brier={s['brier']} ece={s['ece']} bins={len(s['bins'])}")
    print(f"report={args.report} split=val")
    return 0


if __name__ == "__main__":
    sys.exit(main())
