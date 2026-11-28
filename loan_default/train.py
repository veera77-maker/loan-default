"""Baseline training: Logistic Regression, standard vs class-weighted variants.

Reads ONLY data/splits/train.csv — never val or test (NFR-2). Every run logs its
seed and class_weight setting (NFR-1) and persists the fitted model for
downstream evaluation.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TRAIN_CSV = Path("data/splits/train.csv")
TARGET = "default"
VARIANTS = {
    "standard": None,
    "class-weighted": "balanced",
}
NUMERIC = ["age", "annual_income", "employment_years", "loan_amount",
           "loan_term_months", "credit_score", "dti", "num_accounts",
           "prior_defaults", "owns_property"]
CATEGORICAL = ["education"]


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(TRAIN_CSV)
    y = df[TARGET]
    x = df[NUMERIC + CATEGORICAL]
    return x, y


def build_pipeline(class_weight: str | None, seed: int) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    clf = LogisticRegression(max_iter=1000, random_state=seed,
                              class_weight=class_weight)
    return Pipeline([("pre", pre), ("clf", clf)])


def train_variant(variant: str, x: pd.DataFrame, y: pd.Series, seed: int) -> dict:
    class_weight = VARIANTS[variant]
    pipe = build_pipeline(class_weight, seed)
    pipe.fit(x, y)
    loss = float(log_loss(y, pipe.predict_proba(x), labels=[0, 1]))
    run = {
        "variant": variant,
        "seed": seed,
        "class_weight": class_weight,
        "train_log_loss": round(loss, 6),
        "n_iter": int(pipe.named_steps["clf"].n_iter_[0]),
        "train_rows": len(x),
    }
    Path("models").mkdir(exist_ok=True)
    Path("runs").mkdir(exist_ok=True)
    joblib.dump(pipe, f"models/{variant}.joblib")
    Path(f"runs/{variant}.json").write_text(json.dumps(run, indent=2) + "\n")
    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loan_default.train")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    x, y = load_train()
    print(f"train_rows={len(y)} positives={int(y.sum())} seed={args.seed}")
    for variant in args.variants:
        run = train_variant(variant, x, y, args.seed)
        print(f"{run['variant']}: seed={run['seed']} class_weight={run['class_weight']} "
              f"train_log_loss={run['train_log_loss']} n_iter={run['n_iter']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
