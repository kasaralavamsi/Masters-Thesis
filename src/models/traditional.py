"""
Traditional machine learning baselines.

Implements the five baselines of Chapter 3, Section 3.6 / Table 3.1:
  - Logistic Regression
  - Support Vector Machine (linear)
  - Random Forest
  - XGBoost
  - Bidirectional LSTM (optional; requires torch)

The first four use TF-IDF features and run on CPU. The BiLSTM requires PyTorch
and is therefore optional: if torch is unavailable, build_model("bilstm")
raises a clear error rather than failing obscurely.

Each model exposes a uniform sklearn-style interface (fit / predict /
predict_proba) so the pipeline and explainers can treat them interchangeably.

Thesis reference: Chapter 3, Section 3.6; Chapter 4 (training); Chapter 5.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from src.config import GLOBAL_SEED, TFIDF_CONFIG


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(**TFIDF_CONFIG)


def build_logreg(seed: int = GLOBAL_SEED) -> Pipeline:
    """TF-IDF + L2-regularised Logistic Regression."""
    return Pipeline(
        [
            ("tfidf", _tfidf()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def build_svm(seed: int = GLOBAL_SEED) -> Pipeline:
    """TF-IDF + linear SVM, wrapped for probability estimates.

    LinearSVC has no predict_proba; CalibratedClassifierCV adds calibrated
    probabilities (needed for ROC-AUC and SHAP/LIME).
    """
    base = LinearSVC(C=1.0, class_weight="balanced", random_state=seed)
    return Pipeline(
        [
            ("tfidf", _tfidf()),
            ("clf", CalibratedClassifierCV(base, cv=3)),
        ]
    )


def build_random_forest(seed: int = GLOBAL_SEED) -> Pipeline:
    """TF-IDF + Random Forest."""
    return Pipeline(
        [
            ("tfidf", _tfidf()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def build_xgboost(seed: int = GLOBAL_SEED) -> Pipeline:
    """TF-IDF + XGBoost gradient-boosted trees."""
    return Pipeline(
        [
            ("tfidf", _tfidf()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_bilstm(seed: int = GLOBAL_SEED):
    """Bidirectional LSTM with GloVe embeddings (requires torch).

    Returns a thin wrapper exposing fit/predict/predict_proba. Raises a clear
    ImportError if PyTorch is not installed, since the BiLSTM is optional.
    """
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "The BiLSTM baseline requires PyTorch. Install torch, or omit "
            "'bilstm' from the model list to run the other four baselines."
        ) from exc
    from src.models._bilstm import BiLSTMClassifier  # local, torch-dependent

    return BiLSTMClassifier(seed=seed)


_BUILDERS = {
    "logreg": build_logreg,
    "svm": build_svm,
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
    "bilstm": build_bilstm,
}


def build_model(name: str, seed: int = GLOBAL_SEED):
    """Factory: return an unfitted model by name."""
    if name not in _BUILDERS:
        raise KeyError(f"Unknown traditional model '{name}'. Options: {list(_BUILDERS)}")
    return _BUILDERS[name](seed=seed)
