"""Cost-optimal operating threshold, selected on validation data only (FR-4, FR-5).

Invariant enforcement: this module refuses the test split outright. The cost
matrix (FP, FN) is applied here and nowhere else — see cost_model().

Selection rule: coarse grid 0.01..0.99, pick the threshold minimizing
  total_cost = fp_count * fp_cost + fn_count * fn_cost
on the validation split, per variant.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

VAL_CSV = Path("data/splits/val.csv")
TARGET = "default"
VARIANTS = ["standard", "class-weighted"]
FP_COST = 2000
FN_COST = 50000
GRID = [round(x / 100, 2) for x in range(1, 100)]


def cost_model(fp_cost: int, fn_cost: int) -> dict:
    if fp_cost != FP_COST or fn_cost != FN_COST:
        print(f"refused: business cost matrix is fixed at FP={FP_COST} FN={FN_COST}", file=sys.stderr)
        sys.exit(4)
    return {"fp": fp_cost, "fn": fn_cost}


def total_cost(y, pred, fp_cost: int, fn_cost: int) -> tuple[int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(fp), int(fn), int(fp) * fp_cost + int(fn) * fn_cost


def sweep(variant: str, df: pd.DataFrame, fp_cost: int, fn_cost: int) -> dict:
    model = joblib.load(f"models/{variant}.joblib")
    features = df.drop(columns=["applicant_id", TARGET])
    proba = model.predict_proba(features)[:, 1]
    y = df[TARGET]

    rows, best = [], None
    for t in GRID:
        fp, fn, cost = total_cost(y, (proba >= t).astype(int), fp_cost, fn_cost)
        row = {"threshold": t, "fp": fp, "fn": fn, "cost": cost}
        rows.append(row)
        if best is None or cost < best["cost"] or (cost == best["cost"] and t < best["threshold"]):
            best = row
    return {"variant": variant, "best": best, "grid": rows,
            "rows": int(len(y)), "positives": int(y.sum())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loan_default.threshold")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--fp-cost", type=int, default=FP_COST)
    parser.add_argument("--fn-cost", type=int, default=FN_COST)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args(argv)

    if args.split == "test":
        print("refused: threshold selection must never use the test split", file=sys.stderr)
        return 3
    if not args.select:
        print("refused: pass --select to commit to a selection", file=sys.stderr)
        return 2
    cost_model(args.fp_cost, args.fn_cost)

    df = pd.read_csv(VAL_CSV)
    results = [sweep(v, df, args.fp_cost, args.fn_cost) for v in VARIANTS]

    for r in results:
        b = r["best"]
        print(f"{r['variant']:<16} threshold={b['threshold']:<6} fp={b['fp']:<5} fn={b['fn']:<5} "
              f"total_cost={b['cost']}")
    print(f"split=val rows={results[0]['rows']} positives={results[0]['positives']} "
          f"grid=0.01..0.99 fp_cost={args.fp_cost} fn_cost={args.fn_cost}")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/threshold_selection.json").write_text(json.dumps({
        "split": "val",
        "cost_matrix": {"fp": args.fp_cost, "fn": args.fn_cost},
        "grid": "0.01..0.99 step 0.01",
        "results": results,
    }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
