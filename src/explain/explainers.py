"""
Explainability generation and fidelity evaluation.

Implements the H2 framework of Chapter 3, Section 3.9:
  - LIME and SHAP attributions for any sklearn-style text classifier.
  - Three quantitative metrics on those attributions:
        * comprehensiveness (DeYoung et al., 2020)
        * perturbation stability  (Visani et al., 2022)
        * infidelity              (Yeh et al., 2019)

The metrics operate on a classifier's predict_proba and a token-attribution
vector, so they apply uniformly to traditional and (encoder) LLM models.

Thesis reference: Chapter 3, Section 3.9; Chapter 5, Section 5.4.
"""
from __future__ import annotations

import numpy as np

from src.config import LABELS


# --------------------------------------------------------------------------- #
#  LIME
# --------------------------------------------------------------------------- #
def lime_explain(model, text: str, num_features: int = 10, num_samples: int = 1000):
    """Return a LIME explanation for the predicted class of `text`.

    Parameters
    ----------
    model : object
        Must expose predict_proba(list_of_str) -> (n, n_classes).
    text : str
    num_features : int
        Number of tokens to attribute.
    num_samples : int
        Perturbation samples LIME draws.

    Returns
    -------
    list[tuple[str, float]]
        (token, weight) pairs for the predicted class.
    """
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=LABELS)
    proba = model.predict_proba([text])[0]
    predicted = int(np.argmax(proba))
    exp = explainer.explain_instance(
        text,
        model.predict_proba,
        num_features=num_features,
        num_samples=num_samples,
        labels=(predicted,),
    )
    return exp.as_list(label=predicted)


# --------------------------------------------------------------------------- #
#  SHAP
# --------------------------------------------------------------------------- #
def shap_explain(model, texts, max_evals: int = 500):
    """Return SHAP values for a list of texts using the model-agnostic Explainer.

    For tree models, prefer shap.TreeExplainer on the fitted classifier for
    speed; this generic path uses the partition/permutation explainer which
    works for any predict_proba.
    """
    import shap

    masker = shap.maskers.Text()
    explainer = shap.Explainer(
        model.predict_proba, masker, output_names=LABELS, max_evals=max_evals
    )
    return explainer(list(texts))


# --------------------------------------------------------------------------- #
#  Fidelity metrics (H2)
# --------------------------------------------------------------------------- #
def _tokenize(text: str) -> list[str]:
    return text.split()


def comprehensiveness(model, text: str, attributions: dict[str, float], k: int = 5) -> float:
    """Comprehensiveness (DeYoung et al., 2020).

    Drop in predicted-class probability when the top-k attributed tokens are
    removed. Higher = the explanation correctly identified influential tokens.
    """
    tokens = _tokenize(text)
    base_proba = model.predict_proba([text])[0]
    pred = int(np.argmax(base_proba))
    top = sorted(attributions, key=lambda t: abs(attributions[t]), reverse=True)[:k]
    reduced = " ".join(t for t in tokens if t not in set(top))
    if not reduced.strip():
        reduced = "."
    new_proba = model.predict_proba([reduced])[0]
    return float(base_proba[pred] - new_proba[pred])


def stability(model, text: str, n_runs: int = 5, num_samples: int = 500) -> float:
    """Perturbation stability (Visani et al., 2022).

    Mean pairwise cosine similarity between LIME attribution vectors over
    repeated runs. Higher = more stable. Returns a value in [-1, 1].
    """
    runs = []
    for _ in range(n_runs):
        attrs = dict(lime_explain(model, text, num_features=10, num_samples=num_samples))
        runs.append(attrs)
    # Build a common token index.
    vocab = sorted({tok for r in runs for tok in r})
    if not vocab:
        return float("nan")
    vectors = np.array([[r.get(tok, 0.0) for tok in vocab] for r in runs])
    sims = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            a, b = vectors[i], vectors[j]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            if denom > 0:
                sims.append(float(np.dot(a, b) / denom))
    return float(np.mean(sims)) if sims else float("nan")


def infidelity(
    model, text: str, attributions: dict[str, float], n_perturb: int = 20, seed: int = 42
) -> float:
    """Infidelity (Yeh et al., 2019), token-removal variant.

    Expected squared discrepancy between the attribution-implied prediction
    change and the actual change when random token subsets are removed. Lower
    = more faithful.
    """
    rng = np.random.default_rng(seed)
    tokens = _tokenize(text)
    if not tokens:
        return float("nan")
    base_proba = model.predict_proba([text])[0]
    pred = int(np.argmax(base_proba))
    attr_vec = np.array([attributions.get(t, 0.0) for t in tokens])

    discrepancies = []
    for _ in range(n_perturb):
        mask = rng.integers(0, 2, size=len(tokens)).astype(bool)
        if mask.all():
            mask[rng.integers(0, len(tokens))] = False
        kept = " ".join(t for t, m in zip(tokens, mask) if not m)
        if not kept.strip():
            kept = "."
        perturbed_proba = model.predict_proba([kept])[0]
        actual_change = base_proba[pred] - perturbed_proba[pred]
        # Attribution-implied change = sum of attributions of removed tokens.
        implied_change = float(attr_vec[~mask].sum())
        discrepancies.append((implied_change - actual_change) ** 2)
    return float(np.mean(discrepancies))


def evaluate_explanation_quality(model, text: str) -> dict:
    """Compute all three H2 metrics for one (model, text) pair."""
    attrs = dict(lime_explain(model, text, num_features=10, num_samples=500))
    return {
        "comprehensiveness": comprehensiveness(model, text, attrs),
        "stability": stability(model, text, n_runs=3, num_samples=300),
        "infidelity": infidelity(model, text, attrs),
    }
