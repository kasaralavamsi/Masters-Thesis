#!/usr/bin/env python3
"""
Run the explainability evaluation (H2) on the best models of each family.

Computes comprehensiveness, perturbation stability, and infidelity over a
sample of test instances, for each requested model, and saves a tidy CSV for
Chapter 5, Section 5.4.

Example
-------
    python scripts/run_explain.py --corpus drugs --synthetic \
        --models logreg xgboost --n-instances 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR
from src.explain.explainers import comprehensiveness, infidelity, lime_explain, stability
from src.models import traditional
from src.preprocessing.preprocess import prepare_dataframe, stratified_split


def main():
    parser = argparse.ArgumentParser(description="Explainability evaluation (H2).")
    parser.add_argument("--corpus", choices=["drugs", "careopinion"], default="drugs")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--models", nargs="+", default=["logreg", "xgboost"])
    parser.add_argument("--n-instances", type=int, default=20)
    args = parser.parse_args()

    if args.corpus == "drugs":
        from src.data.load_drugs import load_drugs

        tr, te = load_drugs(use_synthetic=args.synthetic)
        df = pd.concat([tr, te], ignore_index=True)[["text", "label"]]
    else:
        from src.data.load_careopinion import load_annotated_careopinion

        df = load_annotated_careopinion(use_synthetic=args.synthetic)

    prepared = prepare_dataframe(df)
    train, _val, test = stratified_split(prepared)
    sample = test.sample(min(args.n_instances, len(test)), random_state=42)

    records = []
    for name in args.models:
        print(f"Explaining {name} ...")
        model = traditional.build_model(name, seed=42)
        model.fit(train["text"].tolist(), train["label_id"].tolist())
        for text in sample["text"]:
            attrs = dict(lime_explain(model, text, num_features=10, num_samples=300))
            records.append(
                {
                    "model": name,
                    "comprehensiveness": comprehensiveness(model, text, attrs),
                    "stability": stability(model, text, n_runs=3, num_samples=200),
                    "infidelity": infidelity(model, text, attrs, n_perturb=15),
                }
            )

    out = pd.DataFrame.from_records(records)
    summary = out.groupby("model").agg(["mean", "std"]).round(4)
    out_path = RESULTS_DIR / f"explain_{args.corpus}.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved per-instance explanation metrics to {out_path}")
    print("\n=== Mean explanation-quality metrics by model ===")
    print(summary)


if __name__ == "__main__":
    main()
