#!/usr/bin/env python3
"""Finalise the comparative results.

Merges every available per-seed metrics CSV in results/ (traditional baselines +
encoder-LLM runs produced by the Colab notebook), writes a unified results
table, and computes the thesis-level Hypothesis-H1 verdict — best LLM vs best
traditional baseline — using the pre-registered statistical protocol in
src/evaluation/statistics.py (Wilcoxon + Bonferroni + bootstrap CI + 5-point
substantive margin).

Run AFTER you have downloaded metrics_drugs_biobert.csv (and ideally
metrics_drugs_clinicalbert.csv) from Colab into results/.

Usage:
    python scripts/finalize_results.py
    python scripts/finalize_results.py --corpus drugs
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LLM_MODELS, RESULTS_DIR, SEEDS, TRADITIONAL_MODELS
from src.pipeline import run_h1_analysis

# Canonical per-seed metrics files, in priority order. The traditional real file
# is the one shipped in results/; LLM files are produced by the Colab notebook.
TRADITIONAL_REAL = [
    "metrics_drugs_real_logreg_svm.csv",
    "metrics_drugs_real_xgboost.csv",
    "metrics_drugs_real_random_forest.csv",
]
LLM_REAL_GLOB = "metrics_drugs_*bert*.csv"   # biobert, clinicalbert


def _load(name_or_path: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / name_or_path if not Path(name_or_path).is_absolute() else Path(name_or_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "model" not in df.columns or "seed" not in df.columns:
        print(f"  ! skipping {p.name}: missing model/seed columns")
        return None
    return df


def gather(corpus: str) -> pd.DataFrame:
    frames = []
    print("Loading traditional baselines:")
    for fname in TRADITIONAL_REAL:
        df = _load(fname)
        if df is not None:
            frames.append(df)
            print(f"  + {fname}: {sorted(df['model'].unique())}")
    print("Loading LLM runs:")
    for path in sorted(glob.glob(str(RESULTS_DIR / LLM_REAL_GLOB))):
        df = _load(path)
        if df is not None:
            frames.append(df)
            print(f"  + {Path(path).name}: {sorted(df['model'].unique())}")
    if not frames:
        raise SystemExit("No metrics CSVs found in results/. Run the baselines "
                         "and/or the Colab notebook first.")
    allm = pd.concat(frames, ignore_index=True)
    # Drop accidental duplicate (model, seed) rows, keep first.
    allm = allm.drop_duplicates(subset=["model", "seed"], keep="first")
    return allm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="drugs")
    args = ap.parse_args()

    allm = gather(args.corpus)
    out_all = RESULTS_DIR / f"metrics_{args.corpus}_all.csv"
    allm.to_csv(out_all, index=False)
    print(f"\nUnified metrics -> {out_all}")

    # Per-model summary table (Chapter 5).
    summary = (allm.groupby("model")["macro_f1"]
               .agg(["mean", "std", "count"]).round(4)
               .sort_values("mean", ascending=False))
    print("\n=== Mean macro-F1 across seeds ===")
    print(summary.to_string())
    summary.to_csv(RESULTS_DIR / f"summary_{args.corpus}_all.csv")

    present = set(allm["model"].unique())
    has_llm = present & set(LLM_MODELS)
    has_trad = present & set(TRADITIONAL_MODELS)
    if not (has_llm and has_trad):
        print("\n[!] Need at least one LLM AND one traditional model for the "
              "thesis-level H1 test.")
        print(f"    LLMs present: {sorted(has_llm) or 'none'} | "
              f"Traditional present: {sorted(has_trad) or 'none'}")
        print("    Run the Colab notebook to add BioBERT/ClinicalBERT, then re-run.")
        return

    # Warn about incomplete seed coverage (Wilcoxon needs the full paired sample).
    for m in present:
        seeds_m = set(allm.loc[allm["model"] == m, "seed"])
        if seeds_m != set(SEEDS):
            print(f"\n[!] Model '{m}' has seeds {sorted(seeds_m)}; expected {SEEDS}. "
                  "Pairing may be incomplete.")

    print("\n=== Thesis-level H1: best LLM vs best traditional baseline ===")
    decision = run_h1_analysis(allm, corpus_tag=f"{args.corpus}_final")
    for k, v in decision.items():
        print(f"  {k}: {v}")

    verdict = "CONFIRMED" if decision["h1_confirmed"] else "NOT confirmed"
    print(f"\nH1 ({decision['best_model_a']} vs {decision['best_model_b']}): {verdict}")
    print(f"  mean macro-F1 difference = {decision['mean_diff']:.4f} "
          f"[95% CI {decision['ci_low']:.4f}, {decision['ci_high']:.4f}]")
    print(f"  Wilcoxon p (two-sided) = {decision['wilcoxon_p']} | "
          f"Bonferroni p = {decision['bonferroni_p']}")

    # ---------------------------------------------------------------------- #
    # Supplementary directional diagnostic (DOES NOT change the registered
    # decision rule above). H1 is a one-directional claim ("LLMs outperform
    # traditional ML"). With only n=5 seeds the smallest achievable TWO-SIDED
    # Wilcoxon p is 0.0625, which can never clear alpha=0.05 after correction.
    # The one-sided (directional) test reaches 0.03125 when all five seed
    # differences favour the LLM. Report both and discuss with the supervisor
    # whether the pre-registered test should be the directional one.
    # ---------------------------------------------------------------------- #
    from scipy.stats import wilcoxon
    pivot = allm.pivot_table(index="seed", columns="model", values="macro_f1")
    a, b = decision["best_model_a"], decision["best_model_b"]
    da = pivot[a].to_numpy(); db = pivot[b].to_numpy()
    n = len(da)
    try:
        _, p_greater = wilcoxon(da, db, alternative="greater")
    except ValueError:
        p_greater = float("nan")
    floor_two = 2 ** -(n - 1)         # min achievable two-sided p
    floor_one = 2 ** -n               # min achievable one-sided p
    print("\n--- supplementary directional diagnostic (not the registered rule) ---")
    print(f"  n = {n} seeds")
    print(f"  one-sided Wilcoxon p ({a} > {b}) = {p_greater:.5f}")
    print(f"  smallest achievable p at n={n}:  two-sided = {floor_two:.5f}, "
          f"one-sided = {floor_one:.5f}")
    if floor_two > 0.05:
        print(f"  [!] With n={n}, the TWO-SIDED test cannot reach alpha=0.05. "
              "Consider pre-registering the one-sided test, or adding seeds.")


if __name__ == "__main__":
    main()
