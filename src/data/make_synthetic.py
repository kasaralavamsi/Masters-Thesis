"""
Synthetic data generator for smoke-testing the pipeline.

The real corpora (UCI Drugs.com and Care Opinion UK) are NOT bundled with this
repository: the former must be downloaded from the UCI repository, the latter
fetched via the Care Opinion API (see load_drugs.py and load_careopinion.py).
This module fabricates a small, structurally-faithful stand-in so that the
entire pipeline can be exercised end-to-end on any machine, including CI, before
the real data is available.

The synthetic text is deliberately simple and is NEVER used for reported
results. It exists only to verify that the code runs and the shapes line up.

Thesis reference: supports the reproducibility provisions of Chapter 4.
"""
from __future__ import annotations

import random

import pandas as pd

from src.config import GLOBAL_SEED, rating_to_polarity

# Vocabulary fragments by polarity, used to fabricate review-like text.
_POSITIVE = [
    "the staff were kind and attentive", "excellent care from start to finish",
    "the nurse explained everything clearly", "felt safe and well looked after",
    "this medication worked wonderfully for me", "no side effects and quick relief",
    "the doctor was patient and reassuring", "highly recommend this treatment",
]
_NEGATIVE = [
    "waited four hours and no one came", "the side effects were unbearable",
    "rude reception staff and poor communication", "my pain was ignored completely",
    "this drug made my symptoms much worse", "felt dismissed by the consultant",
    "appalling lack of cleanliness on the ward", "would not recommend to anyone",
]
_NEUTRAL = [
    "the appointment was on time", "took the tablets as prescribed",
    "an average experience overall", "the ward was as expected",
    "received standard treatment for my condition", "nothing remarkable to report",
    "the process was straightforward", "results were about what I anticipated",
]


def _fabricate_text(polarity: str, rng: random.Random) -> str:
    """Build a short pseudo-review for the given polarity."""
    pool = {"positive": _POSITIVE, "negative": _NEGATIVE, "neutral": _NEUTRAL}[polarity]
    n = rng.randint(1, 3)
    return ". ".join(rng.sample(pool, k=min(n, len(pool)))) + "."


def make_synthetic_drugs(n: int = 600, seed: int = GLOBAL_SEED) -> pd.DataFrame:
    """Generate a synthetic stand-in for the UCI Drugs.com dataset.

    Produces a class-imbalanced sample (positively skewed, mirroring the real
    patient-feedback distribution documented in Chapter 2, Section 2.5).

    Returns
    -------
    pandas.DataFrame
        Columns: review (str), rating (int 1-10), label (str polarity).
    """
    rng = random.Random(seed)
    rows = []
    # Positive skew: ~60% positive, ~25% negative, ~15% neutral.
    weights = {"positive": 0.60, "negative": 0.25, "neutral": 0.15}
    rating_ranges = {"negative": (1, 4), "neutral": (5, 6), "positive": (7, 10)}
    for _ in range(n):
        polarity = rng.choices(
            population=list(weights), weights=list(weights.values()), k=1
        )[0]
        lo, hi = rating_ranges[polarity]
        rating = rng.randint(lo, hi)
        rows.append(
            {
                "review": _fabricate_text(polarity, rng),
                "rating": rating,
                "label": rating_to_polarity(rating),
            }
        )
    return pd.DataFrame(rows)


def make_synthetic_careopinion(n: int = 300, seed: int = GLOBAL_SEED) -> pd.DataFrame:
    """Generate a synthetic stand-in for the annotated Care Opinion corpus.

    Includes deliberately-planted identifiers so the anonymisation pipeline
    (src/data/anonymize.py) can be tested for recall.

    Returns
    -------
    pandas.DataFrame
        Columns: story (str), label (str polarity).
    """
    rng = random.Random(seed + 1)
    rows = []
    weights = {"positive": 0.55, "negative": 0.30, "neutral": 0.15}
    planted_identifiers = [
        " Dr Sarah Khan was excellent.",
        " Email me at jane.doe@example.com.",
        " Call 0161 496 0000 for details.",
        " I live near SW1A 1AA.",
        "",  # many stories have no identifier
        "",
    ]
    for _ in range(n):
        polarity = rng.choices(
            population=list(weights), weights=list(weights.values()), k=1
        )[0]
        text = _fabricate_text(polarity, rng) + rng.choice(planted_identifiers)
        rows.append({"story": text, "label": polarity})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    drugs = make_synthetic_drugs()
    care = make_synthetic_careopinion()
    print("Synthetic Drugs.com sample:")
    print(drugs["label"].value_counts())
    print("\nSynthetic Care Opinion sample:")
    print(care["label"].value_counts())
