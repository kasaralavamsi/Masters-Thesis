#!/usr/bin/env python3
"""
Smoke test: verify the full traditional pipeline runs end-to-end on synthetic
data. Run with `python -m pytest tests/` or `python tests/test_smoke.py`.

These tests confirm code correctness and shape conformance. They do NOT produce
results for the thesis (synthetic data only).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.anonymize import anonymize
from src.data.make_synthetic import make_synthetic_careopinion, make_synthetic_drugs
from src.evaluation.metrics import compute_metrics
from src.evaluation.statistics import benjamini_hochberg, bonferroni, compare_pair, decide_h1
from src.models import traditional
from src.preprocessing.preprocess import (
    corpus_statistics,
    prepare_dataframe,
    stratified_split,
)


def test_synthetic_data_shapes():
    drugs = make_synthetic_drugs(n=200)
    care = make_synthetic_careopinion(n=100)
    assert set(drugs["label"]).issubset({"negative", "neutral", "positive"})
    assert len(drugs) == 200 and len(care) == 100


def test_anonymization_recall():
    text = "Dr Sarah Khan, email jane@example.com, phone 0161 496 0000, SW1A 1AA."
    out = anonymize(text)
    assert "jane@example.com" not in out
    assert "[EMAIL]" in out
    # Regex stage must catch the structured identifiers even without spaCy.
    assert "0161 496 0000" not in out


def test_preprocessing_and_split():
    df = make_synthetic_drugs(n=300).rename(columns={"review": "text"})
    prepared = prepare_dataframe(df)
    assert "label_id" in prepared.columns
    train, val, test = stratified_split(prepared)
    assert len(train) + len(val) + len(test) == len(prepared)
    stats = corpus_statistics(prepared)
    assert stats["n_documents"] == len(prepared)


def test_traditional_models_run():
    df = make_synthetic_drugs(n=400).rename(columns={"review": "text"})
    prepared = prepare_dataframe(df)
    train, _val, test = stratified_split(prepared)
    for name in ["logreg", "svm", "random_forest", "xgboost"]:
        model = traditional.build_model(name, seed=42)
        model.fit(train["text"].tolist(), train["label_id"].tolist())
        proba = model.predict_proba(test["text"].tolist())
        assert proba.shape == (len(test), 3)
        preds = model.predict(test["text"].tolist())
        metrics = compute_metrics(test["label_id"].to_numpy(), preds, proba)
        assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_statistics_protocol():
    rng = np.random.default_rng(0)
    llm = 0.83 + rng.normal(0, 0.01, 5)
    trad = 0.74 + rng.normal(0, 0.01, 5)
    res = compare_pair(llm, trad, "BioBERT", "SVM")
    assert res.mean_diff > 0
    bonf = bonferroni([res.wilcoxon_p, 0.04, 0.5])
    assert all(0 <= p <= 1 for p in bonf)
    bh = benjamini_hochberg([res.wilcoxon_p, 0.04, 0.5])
    assert all(0 <= p <= 1 for p in bh)
    decision = decide_h1(res, bonf[0])
    assert isinstance(decision.h1_confirmed, bool)


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL  {name}: {e}")
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{'All smoke tests passed.' if failures == 0 else f'{failures} failure(s).'}")
    sys.exit(1 if failures else 0)
