#!/usr/bin/env python3
"""
Run the traditional ML baselines on a chosen corpus.

Examples
--------
# Smoke test on synthetic data (no downloads needed):
    python scripts/run_traditional.py --corpus drugs --synthetic

# Real run on the downloaded Drugs.com data:
    python scripts/run_traditional.py --corpus drugs

# On the annotated Care Opinion corpus:
    python scripts/run_traditional.py --corpus careopinion
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import traditional
from src.pipeline import aggregate, run_experiment, run_h1_analysis


def load_corpus(corpus: str, synthetic: bool):
    if corpus == "drugs":
        from src.data.load_drugs import load_drugs

        train, test = load_drugs(use_synthetic=synthetic)
        import pandas as pd

        return pd.concat([train, test], ignore_index=True)[["text", "label"]]
    if corpus == "careopinion":
        from src.data.load_careopinion import load_annotated_careopinion

        return load_annotated_careopinion(use_synthetic=synthetic)
    raise ValueError(f"Unknown corpus '{corpus}'.")


def main():
    parser = argparse.ArgumentParser(description="Run traditional ML baselines.")
    parser.add_argument("--corpus", choices=["drugs", "careopinion"], default="drugs")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logreg", "svm", "random_forest", "xgboost"],
        help="Subset of traditional models (omit bilstm if torch is absent).",
    )
    args = parser.parse_args()

    df = load_corpus(args.corpus, args.synthetic)
    results = run_experiment(
        df, args.models, traditional.build_model, corpus_tag=args.corpus
    )
    print("\n=== Mean macro-F1 across seeds ===")
    print(aggregate(results).round(4))
    print("\n=== H1 analysis ===")
    summary = run_h1_analysis(results, corpus_tag=args.corpus)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
