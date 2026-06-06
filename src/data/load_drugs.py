"""
Loader for the UCI Drug Review dataset (Gräßer et al., 2018).

The dataset is NOT bundled with this repository. It must be downloaded from
the UCI Machine Learning Repository or an equivalent academic mirror.

Expected files in data/raw/:

Preferred original UCI/Kaggle TSV files:
    data/raw/drugsComTrain_raw.tsv
    data/raw/drugsComTest_raw.tsv

Also supported CSV files:
    data/raw/drugsComTrain_raw.csv
    data/raw/drugsComTest_raw.csv

The files should contain at least these columns:
    review, rating

This loader reads the files, maps the 1-10 rating to a three-class polarity
scheme, and returns tidy DataFrames with:
    text, rating, label

Thesis reference: Chapter 3, Section 3.3.1.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW_DIR, rating_to_polarity


TRAIN_CANDIDATES = [
    RAW_DIR / "drugsComTrain_raw.tsv",
    RAW_DIR / "drugsComTrain_raw.csv",
]

TEST_CANDIDATES = [
    RAW_DIR / "drugsComTest_raw.tsv",
    RAW_DIR / "drugsComTest_raw.csv",
]


def _find_existing_file(candidates: list[Path], split_name: str) -> Path:
    """Return the first existing file from a list of possible dataset paths."""
    for path in candidates:
        if path.exists():
            return path

    expected = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"No {split_name} dataset file found.\n"
        f"Expected one of:\n{expected}\n\n"
        "Place the UCI Drugs.com train/test files in data/raw/."
    )


def _read_raw_file(path: Path) -> pd.DataFrame:
    """Read either TSV or CSV Drugs.com file."""
    suffix = path.suffix.lower()

    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")

    if suffix == ".csv":
        return pd.read_csv(path)

    # Fallback for unknown extension.
    return pd.read_csv(path, sep=None, engine="python")


def _read_one(path: Path) -> pd.DataFrame:
    """Read a single Drugs.com file into a tidy DataFrame."""
    df = _read_raw_file(path)

    required_columns = {"review", "rating"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset file {path} is missing required columns: {missing_columns}. "
            f"Available columns are: {list(df.columns)}"
        )

    df["review"] = (
        df["review"]
        .astype(str)
        .str.replace("&#039;", "'", regex=False)
        .str.strip('"')
    )

    df["label"] = df["rating"].astype(float).map(rating_to_polarity)

    return df[["review", "rating", "label"]].rename(columns={"review": "text"})


def load_drugs(use_synthetic: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Drugs.com train and test partitions.

    Parameters
    ----------
    use_synthetic : bool
        If True, return a small synthetic stand-in for smoke tests.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Train and test DataFrames with columns: text, rating, label.
    """
    if use_synthetic:
        from src.data.make_synthetic import make_synthetic_drugs

        full = make_synthetic_drugs(n=600).rename(columns={"review": "text"})
        split = int(len(full) * 0.8)

        return (
            full.iloc[:split].reset_index(drop=True),
            full.iloc[split:].reset_index(drop=True),
        )

    train_file = _find_existing_file(TRAIN_CANDIDATES, "train")
    test_file = _find_existing_file(TEST_CANDIDATES, "test")

    print(f"Loading train dataset from: {train_file}")
    print(f"Loading test dataset from: {test_file}")

    return _read_one(train_file), _read_one(test_file)


if __name__ == "__main__":
    train_df, test_df = load_drugs(use_synthetic=False)
    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    print(train_df["label"].value_counts())