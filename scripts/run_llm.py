#!/usr/bin/env python3
"""
Run the LLM experiments on a chosen corpus. REQUIRES A GPU.

Examples
--------
    python scripts/run_llm.py --corpus drugs --models biobert clinicalbert
    python scripts/run_llm.py --corpus careopinion --models gpt4

GPT-4 requires OPENAI_API_KEY. Llama-3 requires a CUDA GPU with >=12 GB and the
peft + bitsandbytes stack. Encoder models (BioBERT, ClinicalBERT) need ~16 GB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import llm
from src.pipeline import aggregate, run_experiment


def load_corpus(corpus: str, synthetic: bool):
    if corpus == "drugs":
        from src.data.load_drugs import load_drugs
        import pandas as pd

        train, test = load_drugs(use_synthetic=synthetic)
        return pd.concat([train, test], ignore_index=True)[["text", "label"]]
    if corpus == "careopinion":
        from src.data.load_careopinion import load_annotated_careopinion

        return load_annotated_careopinion(use_synthetic=synthetic)
    raise ValueError(f"Unknown corpus '{corpus}'.")


def main():
    parser = argparse.ArgumentParser(description="Run LLM experiments (GPU).")
    parser.add_argument("--corpus", choices=["drugs", "careopinion"], default="drugs")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["biobert", "clinicalbert"],
        choices=["biobert", "clinicalbert", "llama3", "gpt4"],
    )
    # GPT-4 is prompt-only; a single "seed" suffices. Encoders use full SEEDS.
    parser.add_argument("--single-seed", action="store_true", help="Use one seed only.")
    args = parser.parse_args()

    df = load_corpus(args.corpus, args.synthetic)
    seeds = [42] if args.single_seed else None
    kwargs = {"seeds": seeds} if seeds else {}
    results = run_experiment(
        df, args.models, llm.build_model, corpus_tag=f"{args.corpus}_llm", **kwargs
    )
    print("\n=== Mean macro-F1 across seeds (LLMs) ===")
    print(aggregate(results).round(4))


if __name__ == "__main__":
    main()
