"""
Preprocessing: text normalisation and stratified data splitting.

Keeps preprocessing deliberately light. Aggressive normalisation (stemming,
stop-word removal) is avoided because it would discard the evaluative and
conversational markers that distinguish patient feedback (Chapter 2,
Section 2.5) and that the transformer models exploit. The TF-IDF vectoriser
(applied later, in models/traditional.py) handles lowercasing and tokenisation
for the classical baselines.

Thesis reference: Chapter 3, Section 3.6; Chapter 4 (preprocessing pipeline).
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import GLOBAL_SEED, LABEL_TO_ID, TEST_SIZE, VAL_SIZE

_WHITESPACE = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+")


def clean_text(text: str) -> str:
    """Light normalisation: strip URLs, collapse whitespace, trim."""
    text = str(text)
    text = _URL.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def prepare_dataframe(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Clean text and attach integer label ids. Drops empty rows.

    Returns a DataFrame with columns: text, label, label_id.
    """
    out = df.copy()
    out[text_col] = out[text_col].map(clean_text)
    out = out[out[text_col].str.len() > 0].copy()
    out["label_id"] = out["label"].map(LABEL_TO_ID)
    if out["label_id"].isna().any():
        bad = out.loc[out["label_id"].isna(), "label"].unique()
        raise ValueError(f"Unmapped labels encountered: {bad}")
    out["label_id"] = out["label_id"].astype(int)
    return out[[text_col, "label", "label_id"]].reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame,
    seed: int = GLOBAL_SEED,
    text_col: str = "text",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test, stratified by label.

    Proportions from config: TEST_SIZE held out for test, VAL_SIZE (of the
    remaining training portion) held out for validation.

    Returns
    -------
    (train_df, val_df, test_df)
    """
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["label_id"],
        random_state=seed,
    )
    rel_val = VAL_SIZE / (1.0 - TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=rel_val,
        stratify=train_val["label_id"],
        random_state=seed,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def corpus_statistics(df: pd.DataFrame, text_col: str = "text") -> dict:
    """Compute descriptive linguistics for Chapter 5, Section 5.1.

    Reports mean tokens per document, type-token ratio, and class balance -
    the features used to contrast PREMs with clinical notes (Table 2.3).
    """
    tokens_per_doc = df[text_col].str.split().map(len)
    all_tokens = [t.lower() for doc in df[text_col] for t in doc.split()]
    ttr = len(set(all_tokens)) / max(len(all_tokens), 1)
    return {
        "n_documents": int(len(df)),
        "mean_tokens_per_doc": float(tokens_per_doc.mean()),
        "median_tokens_per_doc": float(tokens_per_doc.median()),
        "type_token_ratio": float(ttr),
        "class_balance": df["label"].value_counts(normalize=True).round(3).to_dict(),
    }


if __name__ == "__main__":
    from src.data.load_drugs import load_drugs

    train_raw, _ = load_drugs(use_synthetic=True)
    prepared = prepare_dataframe(train_raw)
    tr, va, te = stratified_split(prepared)
    print(f"Split sizes -> train {len(tr)}, val {len(va)}, test {len(te)}")
    print("Corpus stats:", corpus_statistics(prepared))
