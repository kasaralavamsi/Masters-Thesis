#!/usr/bin/env python3
"""Run selected traditional baselines on the REAL Drugs.com corpus and save to a
distinct results file (does not overwrite existing real CSVs).

Usage:
    python scripts/run_real_extra.py --models xgboost --tag drugs_real_xgboost
    python scripts/run_real_extra.py --models logreg --seeds 13 --tag parity_check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import RESULTS_DIR, SEEDS
from src.data.load_drugs import load_drugs
from src.models import traditional
from src.preprocessing.preprocess import prepare_dataframe, stratified_split
from src.pipeline import run_single_model, aggregate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xgboost"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--tag", default="drugs_real_extra")
    args = ap.parse_args()

    seeds = args.seeds if args.seeds else SEEDS

    train, test = load_drugs(use_synthetic=False)
    df = pd.concat([train, test], ignore_index=True)[["text", "label"]]
    prepared = prepare_dataframe(df)

    records = []
    for seed in seeds:
        tr, _va, te = stratified_split(prepared, seed=seed)
        print(f"[real] split seed={seed}: train={len(tr)} test={len(te)} "
              f"test_dist={te['label'].value_counts().to_dict()}", flush=True)
        for name in args.models:
            print(f"[real] training {name} (seed={seed}) ...", flush=True)
            rec = run_single_model(traditional.build_model, name, tr, te, seed)
            print(f"   -> macro_f1={rec['macro_f1']:.4f} acc={rec['accuracy']:.4f}",
                  flush=True)
            records.append(rec)

    res = pd.DataFrame.from_records(records)
    out = RESULTS_DIR / f"metrics_{args.tag}.csv"
    res.to_csv(out, index=False)
    print(f"\nSaved -> {out}")
    print(aggregate(res).round(4))


if __name__ == "__main__":
    main()
