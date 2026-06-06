# Code Completion Guide — Patient Feedback Sentiment Analysis

This guide finishes the empirical pipeline end to end and produces the **real**
numbers for Chapters 5–6. Follow it in order.

---

## Where things stand

| Stage | Status | Where it runs |
|---|---|---|
| Traditional baselines — LogReg, SVM (real, 5 seeds) | ✅ done | CPU — `results/metrics_drugs_real_logreg_svm.csv` |
| Traditional baselines — XGBoost / Random Forest (real) | ⏳ optional | CPU — `scripts/run_real_extra.py` (your machine) |
| Encoder LLMs — BioBERT, ClinicalBERT (real, 5 seeds) | ⏳ to run | **GPU** — `run_encoder_llm_drugs.ipynb` (Colab) |
| Merge + thesis-level H1 verdict | ✅ tooling ready | CPU — `scripts/finalize_results.py` |

The LogReg and SVM numbers already exist and are paired by seed. The remaining
real numbers are the two encoder LLMs; everything else is wiring that is built
and tested.

---

## The one correctness fact that matters

The real LogReg/SVM results were produced on a **per-seed stratified re-split of
the combined corpus** (test ≈ 43,013 rows for each seed), **not** the original
UCI `train`/`test` files. The Colab notebook reproduces that split *byte for
byte* per seed (verified), so the five BioBERT macro-F1 scores are *paired*
seed-by-seed with the five SVM/LogReg scores. That pairing is what makes the
Wilcoxon signed-rank test in Chapter 5 valid. Do not "simplify" the notebook to
use the raw UCI test file — that would silently break the pairing.

---

## Step 1 — (optional) add the missing traditional baselines on your machine

The free cloud sandbox cannot hold XGBoost/RF in memory on this corpus; your
desktop can. From the project root, in your `.venv`:

```bash
python scripts/run_real_extra.py --models xgboost --tag drugs_real_xgboost
# Random Forest is heavy; allow time and RAM:
python scripts/run_real_extra.py --models random_forest --tag drugs_real_random_forest
```

These write `results/metrics_drugs_real_xgboost.csv` etc., paired by seed.
More baselines simply make "best traditional baseline" stronger; LogReg alone is
already a valid comparator.

## Step 2 — run the encoder LLMs on Colab (the real work)

1. Open `run_encoder_llm_drugs.ipynb` in Google Colab.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. Upload `drugsComTrain_raw.csv` and
   `drugsComTest_raw.csv` when prompted.
4. The notebook asserts the seed-13 test split is exactly 43,013 rows — if that
   assertion fails, stop: your data files differ from the ones the baselines
   used.
5. It trains across all five seeds with fp16 and **checkpoints after each
   seed**. If Colab disconnects, just *Run all* again — finished seeds are
   skipped. Download `metrics_drugs_biobert.csv`.
6. Change `MODEL_KEY` to `"clinicalbert"` in Section 4, *Run all* again, download
   `metrics_drugs_clinicalbert.csv`.

Expected wall-clock on a free T4: roughly 1.5–2.5 hours per encoder for the full
five-seed run.

## Step 3 — merge and get the H1 verdict

Put the downloaded CSV(s) in `results/`, then:

```bash
python scripts/finalize_results.py
```

This writes `results/metrics_drugs_all.csv`, `results/summary_drugs_all.csv`,
and `results/h1_decision_drugs_final.json`, and prints the per-model macro-F1
table plus the best-LLM-vs-best-traditional verdict.

---

## Methodological note you must resolve before writing Chapter 5

With **n = 5 seeds**, the smallest achievable **two-sided** Wilcoxon p-value is
**0.0625**. It therefore can never clear α = 0.05 after Bonferroni — so under the
protocol exactly as registered, H1 cannot be "confirmed" *regardless of how far
ahead BioBERT is*. The finalizer prints this and also reports the **one-sided**
directional p (0.03125 when all five seeds favour the LLM).

H1 is a directional claim ("LLMs *outperform* traditional ML"), so a one-sided
test is defensible — but changing the test after seeing results is itself a
validity problem. Decide with Prof. Schwerk *now*, before the real numbers
exist, between:

1. **Pre-register the one-sided Wilcoxon** as the primary test (clean, principled
   for a directional hypothesis), or
2. **Lead with effect size + bootstrap CI** and treat significance as secondary
   (report the mean macro-F1 gain and its 95% CI against the 5-point margin), or
3. **Add seeds** (e.g. 10) so the two-sided test can reach significance — costly
   for the LLMs.

Whatever you choose, state it in Chapter 3 (Section 3.8) before Chapter 5.

---

## Reproducibility checklist

- All randomness flows from `SEEDS = [13, 42, 101, 2024, 7]` (`src/config.py`).
- Same data files + same seeds + pinned versions → same splits → comparable
  numbers. (LogReg seed-13 reproduces to within 0.001 macro-F1 across library
  versions.)
- Patient text is never committed; only per-seed metric CSVs leave the machine.
