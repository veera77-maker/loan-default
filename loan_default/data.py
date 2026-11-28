"""Dataset foundation: deterministic synthetic data + stratified 60/20/20 splits.

Invariant NFR-2 support: this module writes all three splits to disk and never
hands test rows to any downstream selection code; consumers must ask for a split
by name.
"""

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
N_ROWS = 20_000
TARGET = "default"
COLS = [
    "age", "annual_income", "employment_years", "loan_amount",
    "loan_term_months", "credit_score", "dti", "num_accounts",
    "prior_defaults", "education", "owns_property",
]


def synthesize(seed: int, rows: int = N_ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 65, rows)
    income = np.round(rng.gamma(4.0, 400_000, rows), -2)
    employment = np.clip((age - 21) * rng.uniform(0.2, 0.9, rows), 0, 40).round(1)
    loan_amount = np.round(rng.gamma(2.5, 250_000, rows), -2)
    term = rng.choice([12, 24, 36, 48, 60], rows, p=[0.1, 0.2, 0.35, 0.2, 0.15])
    credit = np.clip(rng.normal(680, 60, rows), 300, 850).astype(int)
    dti = (loan_amount / np.maximum(income, 1)).round(3)
    accounts = rng.integers(0, 15, rows)
    prior = rng.choice([0, 1, 2, 3], rows, p=[0.75, 0.17, 0.06, 0.02])
    education = rng.choice(["high_school", "bachelor", "master", "doctorate"], rows,
                           p=[0.35, 0.4, 0.2, 0.05])
    owns = rng.choice([0, 1], rows, p=[0.55, 0.45])

    # Latent default propensity: business-shaped, noise added so LR must learn it.
    logit = (
        -4.6
        + 1.5 * prior
        + 0.9 * np.clip(dti - 0.4, 0, 2)
        - 0.004 * (credit - 680)
        - 0.08 * employment
        + 0.0000006 * loan_amount
        - 0.25 * (education == "master") - 0.35 * (education == "doctorate")
        - 0.3 * owns
        + rng.normal(0, 0.7, rows)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, p)

    df = pd.DataFrame({
        "age": age, "annual_income": income, "employment_years": employment,
        "loan_amount": loan_amount, "loan_term_months": term, "credit_score": credit,
        "dti": dti, "num_accounts": accounts, "prior_defaults": prior,
        "education": education, "owns_property": owns,
        TARGET: target,
    })
    df.insert(0, "applicant_id", [f"A{i:05d}" for i in range(rows)])
    return df


def make_splits(df: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    train, holdout = train_test_split(
        df, test_size=0.4, random_state=seed, stratify=df[TARGET])
    val, test = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=holdout[TARGET])
    return {"train": train, "val": val, "test": test}


def prepare(seed: int, rows: int, out_dir: str) -> dict[str, dict]:
    df = synthesize(seed, rows)
    raw_dir, split_dir = out_dir + "/raw", out_dir + "/splits"
    import os
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(split_dir, exist_ok=True)
    df.to_csv(raw_dir + "/loan_default.csv", index=False)

    stats = {"seed": seed, "total": len(df),
             "total_rate": round(float(df[TARGET].mean()), 4)}
    for name, part in make_splits(df, seed).items():
        part.to_csv(f"{split_dir}/{name}.csv", index=False)
        stats[name] = {"rows": len(part), "rate": round(float(part[TARGET].mean()), 4)}
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loan_default.data")
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare", help="synthesize data and write stratified splits")
    prep.add_argument("--seed", type=int, default=SEED)
    prep.add_argument("--rows", type=int, default=N_ROWS)
    prep.add_argument("--out", default="data")
    args = parser.parse_args(argv)

    if args.cmd == "prepare":
        stats = prepare(args.seed, args.rows, args.out)
        print(f"seed={stats['seed']} total={stats['total']} default_rate={stats['total_rate']}")
        for name in ("train", "val", "test"):
            s = stats[name]
            print(f"{name}: rows={s['rows']} default_rate={s['rate']}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
