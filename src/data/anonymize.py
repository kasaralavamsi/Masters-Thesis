"""
Two-stage anonymisation pipeline for Care Opinion text.

Implements the de-identification described in Chapter 3, Section 3.5:

  Stage 1 (regex):   structured identifiers - phone numbers, emails, UK
                     postcodes, NHS numbers, dates of birth - replaced with
                     category placeholder tokens.
  Stage 2 (spaCy NER): person, organisation, and geopolitical entities masked
                     using a statistical named-entity recogniser.

The ensemble of rule-based and statistical methods achieves higher recall than
either alone (Murugadoss et al., 2021; Norgeot et al., 2020).

spaCy and its English model are optional dependencies. If spaCy is unavailable,
Stage 2 is skipped with a warning so that Stage 1 still runs (useful for CI).

Thesis reference: Chapter 3, Section 3.5; Chapter 4 (implementation).
"""
from __future__ import annotations

import re
import warnings

# --------------------------------------------------------------------------- #
#  Stage 1 - regular-expression patterns
# --------------------------------------------------------------------------- #
# UK NHS number: 10 digits, often spaced 3-3-4.
_NHS = re.compile(r"\b\d{3}\s?\d{3}\s?\d{4}\b")
# UK phone numbers (landline/mobile, loose).
_PHONE = re.compile(r"\b(?:0\d{2,4}\s?\d{3,4}\s?\d{3,4})\b")
# Email addresses.
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# UK postcodes.
_POSTCODE = re.compile(
    r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b", re.IGNORECASE
)
# Dates of birth (dd/mm/yyyy or similar).
_DOB = re.compile(r"\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b")

_REGEX_RULES = [
    (_EMAIL, "[EMAIL]"),
    (_NHS, "[NHS_NUMBER]"),
    (_PHONE, "[PHONE]"),
    (_POSTCODE, "[POSTCODE]"),
    (_DOB, "[DATE]"),
]


def regex_scrub(text: str) -> str:
    """Apply Stage-1 regex de-identification to a single string."""
    for pattern, token in _REGEX_RULES:
        text = pattern.sub(token, text)
    return text


# --------------------------------------------------------------------------- #
#  Stage 2 - spaCy NER (optional)
# --------------------------------------------------------------------------- #
_NLP = None
_NER_LABELS = {"PERSON": "[PERSON]", "ORG": "[ORG]", "GPE": "[LOCATION]"}


def _get_nlp():
    """Lazily load the spaCy English model; return None if unavailable."""
    global _NLP
    if _NLP is not None:
        return _NLP
    try:
        import spacy

        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError:
            warnings.warn(
                "spaCy model 'en_core_web_sm' not installed. Run "
                "`python -m spacy download en_core_web_sm`. Skipping NER stage."
            )
            _NLP = False
    except ImportError:
        warnings.warn("spaCy not installed; skipping NER stage.")
        _NLP = False
    return _NLP


def ner_scrub(text: str) -> str:
    """Apply Stage-2 NER de-identification. No-op if spaCy is unavailable."""
    nlp = _get_nlp()
    if not nlp:
        return text
    doc = nlp(text)
    # Replace entities from right to left to preserve character offsets.
    out = text
    for ent in sorted(doc.ents, key=lambda e: e.start_char, reverse=True):
        token = _NER_LABELS.get(ent.label_)
        if token:
            out = out[: ent.start_char] + token + out[ent.end_char :]
    return out


def anonymize(text: str) -> str:
    """Full two-stage anonymisation of a single string."""
    return ner_scrub(regex_scrub(str(text)))


def anonymize_series(texts):
    """Vectorised anonymisation over an iterable of strings."""
    return [anonymize(t) for t in texts]


if __name__ == "__main__":
    samples = [
        "Dr Sarah Khan was excellent. Email jane.doe@example.com or call 0161 496 0000.",
        "I live near SW1A 1AA and my NHS number is 485 777 3456.",
        "The staff at Manchester Royal Infirmary were kind.",
    ]
    for s in samples:
        print("RAW :", s)
        print("ANON:", anonymize(s))
        print()
