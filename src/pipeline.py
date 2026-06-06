"""
Experiment orchestrator.

Ties the modules together into the workflow of Chapter 3, Section 3.1:
acquisition -> preprocessing -> (anonymisation) -> training across seeds ->
evaluation -> statistical comparison. Explainability and human evaluation are
run separately (scripts/run_explain.py) because they are computationally
heavier and need only the best models.

This orchestrator runs the traditional baselines end-to-end on CPU. The LLMs
are invoked through the same interface but require a GPU (see scripts/run_llm.py).

Thesis reference: Chapters 3-5.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import RESULTS_DIR, SEEDS
from src.evaluation.metrics import compute_metrics
from src.evaluation.statistics import (
    bonferroni,
    compare_pair,
    decide_h1,
)
from src.preprocessing.preprocess import prepare_dataframe, stratified_split


def run_single_model(build_fn, name: str, train_df, test_df, seed: int) -> dict:
    """Train one model under one seed and return its metrics."""
    model = build_fn(name, seed=seed)
    model.fit(train_df["text"].tolist(), train_df["label_id"].tolist())

    y_true = test_df["label_id"].to_numpy()
    y_pred = model.predict(test_df["text"].tolist())

    try:
        y_proba = model.predict_proba(test_df["text"].tolist())
    except Exception:
        y_proba = None

    metrics = compute_metrics(y_true, y_pred, y_proba)
    metrics["model"] = name
    metrics["seed"] = seed
    return metrics


def run_experiment(
    df: pd.DataFrame,
    model_names: list[str],
    build_fn,
    corpus_tag: str,
    seeds: list[int] = SEEDS,
) -> pd.DataFrame:
    """Train every model under every seed and return a tidy results frame.

    Parameters
    ----------
    df : DataFrame
        Input dataframe with columns: text, label.
    model_names : list[str]
        Names of models to train.
    build_fn : callable
        Factory function: build_fn(name, seed) -> model.
    corpus_tag : str
        Corpus label used in output paths, e.g. "drugs" or "careopinion".
    seeds : list[int]
        Random seeds for repeated experiments.
    """
    prepared = prepare_dataframe(df)
    records = []

    for seed in seeds:
        train, _val, test = stratified_split(prepared, seed=seed)

        for name in model_names:
            print(f"[{corpus_tag}] training {name} (seed={seed}) ...")
            rec = run_single_model(build_fn, name, train, test, seed)
            records.append(rec)

    results = pd.DataFrame.from_records(records)

    out_path = RESULTS_DIR / f"metrics_{corpus_tag}.csv"
    results.to_csv(out_path, index=False)

    print(f"Saved per-run metrics to {out_path}")
    return results


def aggregate(results: pd.DataFrame) -> pd.DataFrame:
    """Return mean and standard deviation of macro-F1 per model across seeds."""
    agg = (
        results.groupby("model")["macro_f1"]
        .agg(["mean", "std", "count"])
        .sort_values("mean", ascending=False)
    )
    return agg


def _write_h1_summary(summary: dict, corpus_tag: str) -> dict:
    """Write H1 summary JSON and return the same summary."""
    out_path = RESULTS_DIR / f"h1_decision_{corpus_tag}.json"
    Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved H1 decision to {out_path}")
    return summary


def run_h1_analysis(results: pd.DataFrame, corpus_tag: str) -> dict:
    """Run H1 comparison.

    Intended comparison:
    - best LLM model vs best traditional baseline.

    Fallback comparison:
    - if only one model family is available, compare best vs second-best model
      and mark it as illustrative_only.

    Safety behavior:
    - if fewer than two models are available, skip H1 comparison gracefully.
    """
    from src.config import LLM_MODELS, TRADITIONAL_MODELS

    pivot = results.pivot_table(
        index="seed",
        columns="model",
        values="macro_f1",
    )

    present = list(pivot.columns)
    llms = [m for m in present if m in LLM_MODELS]
    trads = [m for m in present if m in TRADITIONAL_MODELS]

    means = pivot.mean()

    if llms and trads:
        best_llm = means[llms].idxmax()
        best_trad = means[trads].idxmax()
        illustrative = False
    else:
        ordered = means.sort_values(ascending=False)

        if len(ordered.index) < 2:
            summary = {
                "corpus": corpus_tag,
                "illustrative_only": True,
                "best_model_a": ordered.index[0] if len(ordered.index) == 1 else None,
                "best_model_b": None,
                "mean_diff": None,
                "ci_low": None,
                "ci_high": None,
                "wilcoxon_p": None,
                "bonferroni_p": None,
                "h1_confirmed": False,
                "notes": [
                    "H1 analysis skipped because fewer than two models were provided.",
                    "Run at least two models, or run both traditional and LLM models for the thesis-level H1 comparison."
                ],
            }
            return _write_h1_summary(summary, corpus_tag)

        best_llm = ordered.index[0]
        best_trad = ordered.index[1]
        illustrative = True

    res = compare_pair(
        pivot[best_llm].to_numpy(),
        pivot[best_trad].to_numpy(),
        best_llm,
        best_trad,
    )

    bonf = bonferroni([res.wilcoxon_p])[0]
    decision = decide_h1(res, bonf)

    summary = {
        "corpus": corpus_tag,
        "illustrative_only": illustrative,
        "best_model_a": decision.best_llm,
        "best_model_b": decision.best_traditional,
        "mean_diff": decision.mean_diff,
        "ci_low": decision.ci_low,
        "ci_high": decision.ci_high,
        "wilcoxon_p": decision.wilcoxon_p,
        "bonferroni_p": decision.bonferroni_p,
        "h1_confirmed": decision.h1_confirmed,
        "notes": decision.notes,
    }

    return _write_h1_summary(summary, corpus_tag)