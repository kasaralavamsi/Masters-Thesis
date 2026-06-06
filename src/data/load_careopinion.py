"""
Loader for the Care Opinion UK corpus.

Care Opinion stories are licensed under CC BY-NC-SA 4.0 and accessed via the
version-2 API (https://www.careopinion.org.uk/info/api). Free API access is
granted to unfunded research students whose outputs are open-access; you must
register and obtain an API subscription key before running the live fetch.

This module does two things:
  1. fetch_careopinion(): pull a stratified sample of stories from the live API.
  2. load_annotated_careopinion(): read the manually-annotated CSV produced by
     the annotation sprint (Chapter 3, Section 3.4).

Because API access is discretionary and rate-limited, the live fetch is kept
separate from the rest of the pipeline. The annotated CSV is the artefact the
models actually consume.

Thesis reference: Chapter 3, Section 3.3.2 and Section 3.4.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.config import ANNOTATED_DIR, get_env

ANNOTATED_FILE = ANNOTATED_DIR / "careopinion_annotated.csv"
API_BASE = "https://www.careopinion.org.uk/api/v2"


def fetch_careopinion(
    n: int = 2000,
    subscription_key: str | None = None,
    sleep_s: float = 0.5,
) -> pd.DataFrame:
    """Fetch a sample of stories from the Care Opinion v2 API.

    Requires the `requests` package and a valid subscription key (read from the
    CAREOPINION_KEY environment variable if not passed explicitly).

    Parameters
    ----------
    n : int
        Target number of stories to retrieve.
    subscription_key : str, optional
        API key. Falls back to env var CAREOPINION_KEY.
    sleep_s : float
        Pause between paged requests to respect rate limits.

    Returns
    -------
    pandas.DataFrame
        Columns: opinion_id, story, criticality, service. Sentiment labels are
        NOT supplied by the API and must be added by the annotation process.
    """
    import requests  # local import: only needed for the live fetch

    key = subscription_key or get_env("CAREOPINION_KEY")
    if not key:
        raise RuntimeError(
            "No Care Opinion API key. Set CAREOPINION_KEY or pass "
            "subscription_key=. Register at careopinion.org.uk/info/api."
        )

    headers = {"Authorization": f"Subscription-Key {key}", "Accept": "application/json"}
    collected: list[dict] = []
    skip = 0
    page_size = 100

    while len(collected) < n:
        params = {"take": page_size, "skip": skip}
        resp = requests.get(
            f"{API_BASE}/opinions", headers=headers, params=params, timeout=30
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        for op in batch:
            collected.append(
                {
                    "opinion_id": op.get("id"),
                    "story": op.get("body", ""),
                    "criticality": op.get("criticality"),
                    "service": (op.get("service") or {}).get("name"),
                }
            )
        skip += page_size
        time.sleep(sleep_s)

    return pd.DataFrame(collected[:n])


def load_annotated_careopinion(use_synthetic: bool = False) -> pd.DataFrame:
    """Load the manually-annotated Care Opinion corpus.

    Parameters
    ----------
    use_synthetic : bool
        If True, return a synthetic stand-in instead of reading the CSV.

    Returns
    -------
    pandas.DataFrame
        Columns: text, label.
    """
    if use_synthetic:
        from src.data.make_synthetic import make_synthetic_careopinion

        return make_synthetic_careopinion(n=300).rename(columns={"story": "text"})

    if not Path(ANNOTATED_FILE).exists():
        raise FileNotFoundError(
            f"Expected annotated file at {ANNOTATED_FILE}. Run the annotation "
            "sprint and save a CSV with columns 'text' and 'label'."
        )
    df = pd.read_csv(ANNOTATED_FILE)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Annotated CSV must contain 'text' and 'label' columns.")
    return df[["text", "label"]]


if __name__ == "__main__":
    care = load_annotated_careopinion(use_synthetic=True)
    print(f"Annotated Care Opinion (synthetic): {len(care)} rows")
    print(care["label"].value_counts())
