"""
Central configuration for the patient feedback sentiment analysis study.

This module defines all constants, paths, random seeds, and the label-mapping
scheme used throughout the project. Keeping configuration in one place is a
reproducibility requirement: every script imports from here so that a single
change (e.g. the random seed list) propagates consistently.

Thesis reference: Chapter 3, Section 3.3 (label mapping) and Section 3.8
(five-seed protocol).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
#  Project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATED_DIR = DATA_DIR / "annotated"
RESULTS_DIR = PROJECT_ROOT / "results"

for _d in (RAW_DIR, PROCESSED_DIR, ANNOTATED_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
#  Reproducibility
# --------------------------------------------------------------------------- #
# Five seeds for the statistical protocol (Chapter 3, Section 3.8).
# Each model is trained once per seed; the five resulting macro-F1 scores form
# the paired sample for the Wilcoxon signed-rank test.
SEEDS: list[int] = [13, 42, 101, 2024, 7]

# A single canonical seed for one-off operations (splitting, sampling).
GLOBAL_SEED: int = 42

# --------------------------------------------------------------------------- #
#  Label scheme
# --------------------------------------------------------------------------- #
# Three-class polarity. Order is fixed so that confusion matrices and per-class
# metrics are always reported in the same column order.
LABELS: list[str] = ["negative", "neutral", "positive"]
LABEL_TO_ID: dict[str, int] = {lab: i for i, lab in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {i: lab for lab, i in LABEL_TO_ID.items()}


def rating_to_polarity(rating: float) -> str:
    """Map a 1-10 patient rating to a three-class polarity label.

    Mapping (Chapter 3, Section 3.3.1, following Vijayaraghavan & Basu, 2020):
        1-4  -> negative
        5-6  -> neutral
        7-10 -> positive

    Parameters
    ----------
    rating : float
        Patient-assigned rating on the 1-10 scale.

    Returns
    -------
    str
        One of "negative", "neutral", "positive".
    """
    if rating <= 4:
        return "negative"
    if rating <= 6:
        return "neutral"
    return "positive"


# --------------------------------------------------------------------------- #
#  Data split proportions
# --------------------------------------------------------------------------- #
TEST_SIZE: float = 0.20
VAL_SIZE: float = 0.10  # taken from the training portion

# --------------------------------------------------------------------------- #
#  TF-IDF feature configuration (traditional baselines)
# --------------------------------------------------------------------------- #
TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9,
    "max_features": 50_000,
    "sublinear_tf": True,
}

# --------------------------------------------------------------------------- #
#  Model registry
# --------------------------------------------------------------------------- #
TRADITIONAL_MODELS = ["logreg", "svm", "random_forest", "xgboost", "bilstm"]
LLM_MODELS = ["biobert", "clinicalbert", "llama3", "gpt4"]

# Hugging Face checkpoints for the encoder LLMs (Chapter 3, Table 3.1).
HF_CHECKPOINTS = {
    "biobert": "dmis-lab/biobert-base-cased-v1.1",
    "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
    "llama3": "meta-llama/Meta-Llama-3-8B-Instruct",
}

# OpenAI model string for the proprietary decoder (Chapter 3, Table 3.1).
OPENAI_MODEL = "gpt-4o"


def get_env(key: str, default: str | None = None) -> str | None:
    """Read an environment variable (e.g. OPENAI_API_KEY) without crashing."""
    return os.environ.get(key, default)
