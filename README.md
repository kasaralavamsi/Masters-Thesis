# Patient Feedback Sentiment Analysis — LLMs vs Traditional ML

Research codebase for the M.Sc. thesis *A Comparative Evaluation of Large
Language Models and Traditional Machine Learning for Patient Feedback Sentiment
Analysis* (IU International University of Applied Sciences).

> **Finishing the empirical run?** Read `CODE_COMPLETION_GUIDE.md` first. It
> covers the GPU notebook (`run_encoder_llm_drugs.ipynb`), the merge/H1 step
> (`scripts/finalize_results.py`), the extra-baseline driver
> (`scripts/run_real_extra.py`), and the n=5 significance caveat.

This repository implements the methodology of **Chapter 3** and produces the
results reported in **Chapters 4 and 5**: a controlled comparison of five
traditional ML baselines and four Large Language Models on two patient-feedback
corpora, with an explainability evaluation (SHAP/LIME fidelity + human review)
and a pre-registered statistical protocol.

---

## What runs where

| Component | Hardware | Status |
|---|---|---|
| Traditional baselines (LR, SVM, RF, XGBoost) | CPU | ✅ runs anywhere |
| BiLSTM baseline | CPU/GPU (torch) | optional |
| Encoder LLMs (BioBERT, ClinicalBERT) | **GPU** (~16 GB) | needs CUDA |
| Llama-3-8B (QLoRA) | **GPU** (~12 GB) | needs CUDA + peft + bitsandbytes |
| GPT-4 / GPT-4o | API | needs `OPENAI_API_KEY` |
| SHAP / LIME + fidelity metrics | CPU | ✅ runs anywhere |
| Statistical protocol | CPU | ✅ runs anywhere |
| Anonymisation (regex + spaCy NER) | CPU | ✅ (NER needs spaCy model) |

The traditional pipeline runs on any laptop. **The LLM experiments require a
GPU** — use Google Colab (free T4) or Kaggle (free P100/T4) if you do not have
one locally.

---

## Quick start (CPU, synthetic data — no downloads)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm        # for the NER anonymisation stage

# Verify everything works:
python tests/test_smoke.py

# Run the traditional baselines on synthetic data:
python scripts/run_traditional.py --corpus drugs --synthetic

# Explainability metrics (H2):
python scripts/run_explain.py --corpus drugs --synthetic --models logreg xgboost
```

`--synthetic` uses a small fabricated dataset so you can confirm the code runs
before downloading the real corpora. **Synthetic results are never reported in
the thesis.**

---

## Real data

### 1. UCI Drugs.com (primary corpus)

Download from the UCI Machine Learning Repository (CC BY 4.0):
<https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com>

Place the files at:

```
data/raw/drugsComTrain_raw.tsv
data/raw/drugsComTest_raw.tsv
```

Then:

```bash
python scripts/run_traditional.py --corpus drugs
```

### 2. Care Opinion UK (secondary corpus)

Register for a research API key at <https://www.careopinion.org.uk/info/api>
(CC BY-NC-SA 4.0; free for unfunded research with open-access output). Set the
key and fetch:

```bash
export CAREOPINION_KEY="your-key"
python -c "from src.data.load_careopinion import fetch_careopinion; \
           fetch_careopinion(2000).to_csv('data/raw/careopinion_raw.csv', index=False)"
```

Annotate the fetched stories following the protocol in Chapter 3, Section 3.4
(two annotators + adjudicator, Cohen's κ ≥ 0.70), and save the labelled file as:

```
data/annotated/careopinion_annotated.csv     # columns: text,label
```

Then:

```bash
python scripts/run_traditional.py --corpus careopinion
```

---

## Running the LLMs (GPU)

On Colab / Kaggle / a CUDA machine:

```bash
pip install torch transformers peft bitsandbytes accelerate sentencepiece
pip install openai          # only if running GPT-4

# Encoder LLMs (full fine-tuning):
python scripts/run_llm.py --corpus drugs --models biobert clinicalbert

# GPT-4 (prompting; one pass):
export OPENAI_API_KEY="your-key"
python scripts/run_llm.py --corpus drugs --models gpt4 --single-seed
```

Per-run metrics are written to `results/metrics_<corpus>.csv` and
`results/metrics_<corpus>_llm.csv`. Combine them and run the H1 analysis to
compare the best LLM against the best traditional baseline.

---

## Project layout

```
src/
  config.py                 single source of truth: seeds, labels, paths
  data/
    load_drugs.py           UCI Drugs.com loader
    load_careopinion.py     Care Opinion API + annotated CSV loader
    anonymize.py            two-stage regex + spaCy NER de-identification
    make_synthetic.py       fabricated stand-in for smoke tests
  preprocessing/
    preprocess.py           cleaning, stratified splits, corpus statistics
  models/
    traditional.py          LR, SVM, RF, XGBoost, BiLSTM
    _bilstm.py              torch BiLSTM (optional)
    llm.py                  BioBERT, ClinicalBERT, Llama-3 (QLoRA), GPT-4
  explain/
    explainers.py           LIME, SHAP, comprehensiveness/stability/infidelity
  evaluation/
    metrics.py              macro-F1 and the full metric suite
    statistics.py           Shapiro–Wilk, Wilcoxon, Bonferroni, BH-FDR, bootstrap
  pipeline.py               orchestrator: train across seeds, evaluate, test H1
scripts/
  run_traditional.py        CPU baselines
  run_llm.py                GPU LLMs
  run_explain.py            H2 explainability metrics
tests/
  test_smoke.py             end-to-end verification on synthetic data
configs/
  experiment.yaml           human-readable settings snapshot
```

---

## Mapping to thesis chapters

- **Chapter 3 (Methodology)** — every design decision here is documented in
  `configs/experiment.yaml` and the module docstrings.
- **Chapter 4 (Implementation)** — software stack (`requirements.txt`),
  preprocessing (`preprocess.py`), training (`models/`, `pipeline.py`),
  reproducibility (`config.py` seeds).
- **Chapter 5 (Results)** — `results/metrics_*.csv` (RQ1/H1),
  `results/explain_*.csv` (RQ2/H2), `results/h1_decision_*.json`.

## Reproducibility

All randomness flows from `src/config.SEEDS`. Each model trains once per seed;
the five macro-F1 scores form the paired sample for the Wilcoxon test. Set the
same seeds, the same data files, and the pinned dependency versions to
reproduce the reported numbers.

## Licence and ethics

Patient text is never committed (see `.gitignore`). Care Opinion data is
CC BY-NC-SA 4.0; cite accordingly. Follow the anonymisation, encryption, and
3-year-retention provisions of Chapter 3, Section 3.11.
