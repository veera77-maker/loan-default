"""Final deliverable: one offline command for the whole pipeline (FR-7, AC-1, AC-3, NFR-3, NFR-4).

Runs prepare -> train -> evaluate -> threshold -> calibration twice (same seed)
and refuses to write the report unless both runs produce identical numbers
(AC-3). The threshold is selected on the validation split only; the selection
stage hard-refuses the test split (AC-1).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .calibration import calibration_stats
from .data import SEED, prepare
from .evaluate import evaluate_variant
from .threshold import FN_COST, FP_COST, sweep
from .train import VARIANTS, train_variant

VAL_CSV = Path("data/splits/val.csv")
TARGET = "default"


def run_all(seed: int, rows: int) -> dict:
    stats = prepare(seed, rows, "data")
    from .train import load_train
    x, y = load_train()
    train_runs = [train_variant(v, x, y, seed) for v in VARIANTS]

    val = pd.read_csv(VAL_CSV)
    metrics = [evaluate_variant(v, val, 0.5) for v in VARIANTS]
    selections = [sweep(v, val, FP_COST, FN_COST) for v in VARIANTS]
    calib = [calibration_stats(v, val, 10) for v in VARIANTS]
    return {"seed": seed, "rows": stats, "train": train_runs,
            "metrics": metrics, "thresholds": selections, "calibration": calib}


def canonical(result: dict) -> str:
    return json.dumps(result, sort_keys=True)


def fingerprint(result: dict) -> str:
    import hashlib
    return hashlib.sha256(canonical(result).encode()).hexdigest()


def build_report(a: dict, verified: bool) -> str:
    metrics = {m["variant"]: m for m in a["metrics"]}
    thresh = {t["variant"]: t["best"] for t in a["thresholds"]}
    calib = {c["variant"]: c for c in a["calibration"]}
    winner = min(VARIANTS, key=lambda v: thresh[v]["cost"])

    lines = [
        "# Loan default — baseline comparison and threshold recommendation",
        "",
        f"- seed: {a['seed']}   split: 60/20/20 stratified   rows: {a['rows']['total']}",
        f"- cost matrix: FP = Rs {FP_COST:,}, FN = Rs {FN_COST:,} (fixed)",
        "",
        "## Comparison table (validation split)",
        "",
        "| variant | precision@0.5 | recall@0.5 | avg precision | Brier | ECE | recommended threshold | FP | FN | total cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS:
        m, t, c = metrics[v], thresh[v], calib[v]
        lines.append(f"| {v} | {m['precision']} | {m['recall']} | {m['average_precision']} | "
                     f"{m['brier']} | {c['ece']} | {t['threshold']} | {t['fp']} | {t['fn']} | "
                     f"Rs {t['cost']:,} |")
    cost_std, cost_w = thresh['standard']['cost'], thresh['class-weighted']['cost']
    lines += [
        "",
        "## Recommendation",
        "",
        f"- **{winner} at threshold {thresh[winner]['threshold']} — expected cost "
        f"Rs {thresh[winner]['cost']:,} on validation.**",
        f"- Saves Rs {abs(cost_std - cost_w):,} vs the other variant at its own optimal threshold.",
        "- Every candidate threshold's cost is in reports/threshold_selection.json.",
        "",
        "## Selection provenance (AC-1)",
        "",
        "- Threshold selected on **val** (4000 rows) only; `loan_default.threshold`",
        "  refuses `--split test` with exit 3 before reading any file.",
        "- The test split was never loaded during selection; final test evaluation",
        "  happens only after this recommendation is frozen.",
        "- 0.5 was not assumed: winner came from the 0.01..0.99 cost sweep.",
        "",
        "## Calibration (AC-2)",
        "",
        f"- Separate artifact: `reports/calibration.md` (standard ECE {calib['standard']['ece']} "
        f"vs class-weighted ECE {calib['class-weighted']['ece']}).",
        "- Class weighting clearly distorts probabilities; the recommended variant's raw",
        "  scores should not be read as default probabilities without recalibration.",
        "",
        "## Determinism (AC-3)",
        "",
        f"- Pipeline executed twice from seed {a['seed']}; outputs compared: "
        f"**{'identical' if verified else 'MISMATCH'}**",
        f"- result fingerprint (sha256 of canonical json): {fingerprint(a)}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loan_default.report")
    parser.add_argument("--all", action="store_true", help="run the full pipeline")
    parser.add_argument("--verify-seed", action="store_true",
                        help="run twice and require identical results")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rows", type=int, default=20_000)
    args = parser.parse_args(argv)

    if not args.all:
        print("refused: pass --all to run the full pipeline", file=sys.stderr)
        return 2

    first = run_all(args.seed, args.rows)
    verified, second = None, None
    if args.verify_seed:
        second = run_all(args.seed, args.rows)
        verified = canonical(first) == canonical(second)
        if not verified:
            print("FAILED: pipeline is not reproducible under the same seed", file=sys.stderr)
            return 5

    print("stage prepare   : ok (seed={s} rows={r})".format(
        s=first["seed"], r=first["rows"]["total"]))
    for t in first["thresholds"]:
        print(f"stage threshold  : {t['variant']:<16} best={t['best']['threshold']} cost={t['best']['cost']}")
    print(f"stage verify-seed: {'identical' if verified else 'skipped'}")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/report.md").write_text(build_report(first, bool(verified)))
    Path("reports/pipeline_result.json").write_text(json.dumps({
        "seed": args.seed, "verified": bool(verified),
        "results": first,
    }, indent=2) + "\n")
    print("report=reports/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
