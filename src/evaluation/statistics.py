"""
Statistical testing protocol for hypothesis confirmation.

Implements the protocol specified in Chapter 3, Section 3.8 and depicted in
Figure 3.3:

  1. Shapiro-Wilk normality pre-check on paired differences.
  2. Wilcoxon signed-rank test (primary, non-parametric).
  3. Paired t-test (confirmatory, only if normality holds).
  4. Bonferroni correction (primary multiple-comparison adjustment).
  5. Benjamini-Hochberg FDR (secondary adjustment).
  6. Bootstrap 95% confidence interval on the mean difference.
  7. H1 decision: reject null only if the Wilcoxon test is significant at the
     Bonferroni threshold AND the lower CI bound exceeds the 5-point margin.

The protocol follows Demšar (2006) for classifier comparison and
Benjamini & Hochberg (1995) for FDR control.

Thesis reference: Chapter 3, Section 3.8; Chapter 5, Section 5.3.3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

# Substantive-significance margin for H1 (Chapter 3, Section 3.2): 5 points.
H1_MARGIN = 0.05
ALPHA = 0.05


@dataclass
class PairwiseResult:
    """Outcome of a single pairwise model comparison."""

    model_a: str
    model_b: str
    mean_a: float
    mean_b: float
    mean_diff: float
    shapiro_p: float
    normal: bool
    wilcoxon_stat: float
    wilcoxon_p: float
    ttest_p: float | None
    ci_low: float
    ci_high: float


def shapiro_normality(diffs: np.ndarray) -> tuple[float, bool]:
    """Shapiro-Wilk test on paired differences. Returns (p_value, is_normal).

    With n=5 seeds the test has low power, so a non-rejection is treated
    cautiously: the Wilcoxon test remains primary regardless.
    """
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) < 3 or np.allclose(diffs, diffs[0]):
        return float("nan"), False
    _, p = stats.shapiro(diffs)
    return float(p), bool(p > ALPHA)


def bootstrap_ci(
    diffs: np.ndarray, n_boot: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI on the mean of paired differences."""
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    boot_means = np.array(
        [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(n_boot)]
    )
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def compare_pair(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    name_a: str,
    name_b: str,
    seed: int = 42,
) -> PairwiseResult:
    """Run the full paired comparison between two models' per-seed scores.

    Parameters
    ----------
    scores_a, scores_b : array-like
        Per-seed macro-F1 scores (same length, paired by seed).
    name_a, name_b : str
        Model identifiers.

    Returns
    -------
    PairwiseResult
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Paired score arrays must have equal length.")
    diffs = a - b

    shapiro_p, normal = shapiro_normality(diffs)

    # Wilcoxon requires non-zero differences; guard the degenerate case.
    if np.allclose(diffs, 0):
        w_stat, w_p = float("nan"), 1.0
    else:
        w_stat, w_p = stats.wilcoxon(a, b)
        w_stat, w_p = float(w_stat), float(w_p)

    t_p = None
    if normal:
        _, t_p = stats.ttest_rel(a, b)
        t_p = float(t_p)

    ci_low, ci_high = bootstrap_ci(diffs, seed=seed)

    return PairwiseResult(
        model_a=name_a,
        model_b=name_b,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        mean_diff=float(diffs.mean()),
        shapiro_p=shapiro_p,
        normal=normal,
        wilcoxon_stat=w_stat,
        wilcoxon_p=w_p,
        ttest_p=t_p,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def bonferroni(p_values: list[float]) -> list[float]:
    """Bonferroni-adjusted p-values (clipped at 1.0)."""
    m = len(p_values)
    return [min(p * m, 1.0) for p in p_values]


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order]
    adj = ranked * m / (np.arange(1, m + 1))
    # Enforce monotonicity from the largest p-value downward.
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out.tolist()


@dataclass
class H1Decision:
    """Final H1 outcome combining significance and substantive thresholds."""

    best_llm: str
    best_traditional: str
    mean_diff: float
    ci_low: float
    ci_high: float
    wilcoxon_p: float
    bonferroni_p: float
    significant: bool
    exceeds_margin: bool
    h1_confirmed: bool
    notes: list[str] = field(default_factory=list)


def decide_h1(
    result: PairwiseResult,
    bonferroni_p: float,
    margin: float = H1_MARGIN,
) -> H1Decision:
    """Apply the H1 decision rule (Chapter 3, Section 3.8, Figure 3.3).

    H1 is confirmed only if BOTH:
      (a) the Wilcoxon test is significant at the Bonferroni-corrected threshold;
      (b) the lower bound of the 95% bootstrap CI on the mean macro-F1
          difference exceeds the substantive margin (5 points).
    """
    significant = bonferroni_p < ALPHA
    exceeds = result.ci_low > margin
    confirmed = significant and exceeds
    notes = []
    if significant and not exceeds:
        notes.append(
            "Statistically significant but the CI lower bound does not clear the "
            "5-point substantive margin: report the actual effect size, do not "
            "claim H1 confirmation."
        )
    if not significant:
        notes.append("Not significant after Bonferroni correction.")
    return H1Decision(
        best_llm=result.model_a,
        best_traditional=result.model_b,
        mean_diff=result.mean_diff,
        ci_low=result.ci_low,
        ci_high=result.ci_high,
        wilcoxon_p=result.wilcoxon_p,
        bonferroni_p=bonferroni_p,
        significant=significant,
        exceeds_margin=exceeds,
        h1_confirmed=confirmed,
        notes=notes,
    )


if __name__ == "__main__":
    # Illustrative demonstration with fabricated per-seed scores.
    rng = np.random.default_rng(0)
    llm = 0.82 + rng.normal(0, 0.01, 5)
    trad = 0.74 + rng.normal(0, 0.01, 5)
    res = compare_pair(llm, trad, "BioBERT", "SVM")
    bonf = bonferroni([res.wilcoxon_p])[0]
    decision = decide_h1(res, bonf)
    print(f"mean diff = {res.mean_diff:.4f}  95% CI = [{res.ci_low:.4f}, {res.ci_high:.4f}]")
    print(f"Wilcoxon p = {res.wilcoxon_p:.4f}  Bonferroni p = {bonf:.4f}")
    print(f"H1 confirmed: {decision.h1_confirmed}")
