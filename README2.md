# Patient Feedback Sentiment Analysis — LLMs vs Traditional ML

Research codebase for the M.Sc. thesis *A Comparative Evaluation of Large
Language Models and Traditional Machine Learning for Patient Feedback Sentiment
Analysis* (IU International University of Applied Sciences).
Author: Vamshi Krishna Kasarla (92202958) · Supervisor: Prof. Dr. Anne Schwerk.

> **New here / picking this back up? Read Section "HOW TO RUN — START TO FINISH"
> below.** It is the only checklist you need. Most of it happens in Google
> Colab; only the last step happens in VSCode.

---

## Locked scope (confirmed)

The empirical study uses a **single corpus** and a **two-vs-two** model
comparison:

```
Corpus:                UCI Drugs.com only
Traditional ML:        Logistic Regression, SVM
Transformer models:    BioBERT, ClinicalBERT
Primary hypothesis H1: best transformer  vs  best traditional baseline
```

Deliberately excluded (documented as limitations / future work):

- **Care Opinion UK** — excluded. API v2 is subscription-scoped and would also
  require a manual two-annotator labelling study; not feasible in the timeline.
  Recorded as a threat to external validity.
- **Llama-3-8B (QLoRA)** — future work (GPU + QLoRA complexity).
- **GPT-4o** — future work (paid API; returns hard labels only).
- **Human evaluation of explanations** — rescoped / future work.

---

## HOW TO RUN — START TO FINISH

There are three places things happen: **(A) your laptop (VSCode)**,
**(B) Google Colab (GPU)**, **(C) back on your laptop**. Do them in order.

### A. On your laptop — traditional baselines (ALREADY DONE ✅)

LogReg and SVM are already trained for all five seeds. The file
`results/metrics_drugs_real_logreg_svm.csv` exists. You do **not** need to redo
this. (If you ever want to re-run: `python scripts/run_traditional.py --corpus drugs`.)

### B. In Google Colab — BioBERT, then ClinicalBERT (THIS IS YOUR NEXT STEP)

You run the GPU models in Colab because your laptop has no suitable GPU.

1. Go to <https://colab.research.google.com> and sign in.
2. **File → Upload notebook**, and choose `run_encoder_llm_drugs.ipynb` from
   this project folder.
3. **Runtime → Change runtime type → T4 GPU → Save.**
4. **Runtime → Run all.**
5. The notebook pauses at a **"Choose Files"** button (Section 3). Click it and
   upload **both**:
   ```
   drugsComTrain_raw.csv
   drugsComTest_raw.csv
   ```
   (the same two files in your local `data/raw/`).
6. It checks the data, then trains **BioBERT** across all five seeds. A safety
   check confirms the seed-13 test split is exactly 43,013 rows — if that fails,
   stop, because your data files differ from the ones the baselines used.
   It **saves progress after each seed**, so if Colab disconnects you just
   *Run all* again and finished seeds are skipped.
7. When it finishes, it downloads:
   ```
   metrics_drugs_biobert.csv
   ```
8. Now switch to ClinicalBERT: in **Section 4 (Configuration)**, change
   ```python
   MODEL_KEY = "biobert"
   ```
   to
   ```python
   MODEL_KEY = "clinicalbert"
   ```
9. **Runtime → Run all** again. It downloads:
   ```
   metrics_drugs_clinicalbert.csv
   ```

Expect roughly 1.5–2.5 hours per model on a free T4.

### C. Back on your laptop — merge and get the result

10. Copy both downloaded files into your local results folder so it contains:
    ```
    results/metrics_drugs_real_logreg_svm.csv   (already there)
    results/metrics_drugs_biobert.csv           (from Colab)
    results/metrics_drugs_clinicalbert.csv      (from Colab)
    ```
11. In the VSCode terminal (PowerShell), from the project root, run:
    ```powershell
    python scripts/finalize_results.py
    ```
12. This prints the per-model macro-F1 table and the **H1 verdict** (best
    transformer vs best traditional baseline), and writes:
    ```
    results/metrics_drugs_all.csv
    results/summary_drugs_all.csv
    results/h1_decision_drugs_final.json
    ```
    Those three files are the real numbers for **Chapter 5**.

That is the whole empirical run. Send the two Colab CSVs (and the printed
finalize output) on for the write-up.

---

## Files you will touch

| File | Where it runs | What it does |
|---|---|---|
| `scripts/run_traditional.py` | laptop (CPU) | LogReg, SVM — already done |
| `run_encoder_llm_drugs.ipynb` | **Colab (GPU)** | BioBERT, then ClinicalBERT |
| `scripts/finalize_results.py` | laptop (CPU) | merge all CSVs → final H1 result |
| `scripts/run_real_extra.py` | laptop (CPU) | *optional* extra baselines (XGBoost/RF) |
| `scripts/run_explain.py` | laptop (CPU) | *later* SHAP/LIME explainability (H2) |

---

## Quick start for verifying the code (synthetic data, no downloads)

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
python tests/test_smoke.py                          # all checks should pass
python scripts/run_traditional.py --corpus drugs --synthetic
```

`--synthetic` uses a tiny fabricated dataset to confirm the code runs.
**Synthetic results are never reported in the thesis.**

---

## Methodological note to settle with the supervisor (before Chapter 5)

With **n = 5 seeds**, the smallest possible **two-sided** Wilcoxon p-value is
**0.0625**, which can never clear α = 0.05 after correction — so H1 can never be
"confirmed" under the two-sided rule *no matter how strong BioBERT is*.
`finalize_results.py` therefore also reports the **one-sided** directional p
(0.03125 when all five seeds favour the transformer). Because H1 is directional
("transformers *outperform* traditional ML"), agree with Prof. Schwerk to either
(a) pre-register the one-sided test, (b) lead with effect size + bootstrap CI, or
(c) add seeds. Decide this before writing the results.

---

## Project layout

```
src/
  config.py                 single source of truth: seeds, labels, paths
  data/
    load_drugs.py           UCI Drugs.com loader
    load_careopinion.py     Care Opinion loader (UNUSED — corpus excluded)
    anonymize.py            regex + spaCy NER de-identification
    make_synthetic.py       fabricated stand-in for smoke tests
  preprocessing/preprocess.py   cleaning, stratified splits, corpus statistics
  models/
    traditional.py          LogReg, SVM, RF, XGBoost, BiLSTM
    llm.py                  BioBERT, ClinicalBERT (encoder); Llama-3/GPT-4 stubs
  explain/explainers.py     LIME, SHAP, comprehensiveness/stability/infidelity
  evaluation/
    metrics.py              macro-F1 and the full metric suite
    statistics.py           Shapiro–Wilk, Wilcoxon, Bonferroni, BH-FDR, bootstrap
  pipeline.py               orchestrator: train across seeds, evaluate, test H1
scripts/
  run_traditional.py        CPU baselines (LogReg, SVM done)
  run_encoder_llm_drugs.ipynb  GPU encoder LLMs (Colab) — BioBERT/ClinicalBERT
  run_real_extra.py         optional extra real baselines (XGBoost/RF)
  finalize_results.py       merge metrics + final H1 verdict
  run_explain.py            H2 explainability metrics
tests/test_smoke.py         end-to-end verification on synthetic data
configs/experiment.yaml     human-readable settings snapshot
```

## Mapping to thesis chapters

- **Chapter 3 (Methodology)** — settings in `configs/experiment.yaml` + docstrings.
- **Chapter 4 (Implementation)** — `requirements.txt`, `preprocess.py`,
  `models/`, `pipeline.py`, seeds in `config.py`.
- **Chapter 5 (Results)** — `results/metrics_drugs_all.csv`,
  `results/summary_drugs_all.csv`, `results/h1_decision_drugs_final.json`.

## Reproducibility & ethics

All randomness flows from `SEEDS = [13, 42, 101, 2024, 7]`. Same data files +
same seeds + pinned versions → identical splits → comparable numbers. Patient
text is never committed; only per-seed metric CSVs leave the machine. Drugs.com
is CC BY 4.0 (Gräßer et al., 2018); cite accordingly.
