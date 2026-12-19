"""Statistical analysis of per-image biometric results (no model or GPU required).

Works directly on the per-image prediction CSVs written by
``src/postprocessing/run_postprocessing.py`` (e.g. ``reports/test_biometric_predictions_raw_norm.csv``),
so it can be re-run for any model (Phase 2 baseline or Phase 3 final model).

Provides:
  * Bootstrap 95% confidence intervals for mean AD, MD and DSC.
  * Bland-Altman agreement analysis (bias, 95% limits of agreement, proportional-bias fit).
  * Relative HC error (% of true HC), overall and per trimester.
  * Paired Wilcoxon signed-rank comparison between two models evaluated on the same images.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.config import RANDOM_SEED


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = RANDOM_SEED,
) -> Dict[str, float]:
    """Percentile bootstrap confidence interval for a statistic of per-image values.

    Resamples the images with replacement ``n_boot`` times, recomputes the statistic each
    time, and returns the (alpha/2, 1 - alpha/2) percentiles of the resampled statistics.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_stats = np.array([statistic(arr[row]) for row in idx], dtype=np.float64)
    return {
        "estimate": float(statistic(arr)),
        "ci_low": float(np.percentile(boot_stats, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0))),
    }


def bland_altman(pred_hc_mm: Sequence[float], gt_hc_mm: Sequence[float]) -> Dict[str, float]:
    """Bland-Altman agreement statistics between predicted and ground-truth HC (mm).

    bias = mean(pred - gt); limits of agreement = bias +/- 1.96 * SD(pred - gt).
    Proportional bias is tested by regressing the difference on the pairwise mean.
    """
    pred = np.asarray(pred_hc_mm, dtype=np.float64)
    gt = np.asarray(gt_hc_mm, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(gt)
    pred, gt = pred[ok], gt[ok]
    diff = pred - gt
    mean_pair = (pred + gt) / 2.0
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    reg = stats.linregress(mean_pair, diff)
    return {
        "n": int(diff.size),
        "bias_mm": bias,
        "sd_diff_mm": sd,
        "loa_low_mm": bias - 1.96 * sd,
        "loa_high_mm": bias + 1.96 * sd,
        "prop_bias_slope_mm_per_mm": float(reg.slope),
        "prop_bias_intercept_mm": float(reg.intercept),
        "prop_bias_r": float(reg.rvalue),
        "prop_bias_p": float(reg.pvalue),
    }


def add_relative_error(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``rel_err_pct`` = 100 * AD / GT HC (error relative to head size)."""
    df = pred_df.copy()
    df["rel_err_pct"] = 100.0 * df["ad_mm"] / df["gt_hc_mm"]
    return df


def relative_error_by_trimester(pred_df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Mean absolute and relative HC error per trimester (relative error exposes small-head failures)."""
    df = add_relative_error(pred_df)
    rows = []
    for tri, sub in df.groupby("trimester", sort=True):
        rows.append(
            {
                "model": label,
                "trimester": tri,
                "n_images": int(len(sub)),
                "ad_mean_mm": round(float(sub["ad_mm"].mean()), 2),
                "md_mean_mm": round(float(sub["md_mm"].mean()), 2),
                "rel_err_mean_pct": round(float(sub["rel_err_pct"].mean()), 2),
                "rel_err_median_pct": round(float(sub["rel_err_pct"].median()), 2),
            }
        )
    return pd.DataFrame(rows)


def summarize_with_confidence_intervals(
    pred_df: pd.DataFrame,
    label: str,
    n_boot: int = 5000,
    seed: int = RANDOM_SEED,
    failure_ad_mm: float = 5.0,
) -> Dict[str, object]:
    """One-row summary: point estimates + bootstrap 95% CIs + Bland-Altman + failure counts."""
    df = add_relative_error(pred_df)
    ad = bootstrap_ci(df["ad_mm"], n_boot=n_boot, seed=seed)
    md = bootstrap_ci(df["md_mm"], n_boot=n_boot, seed=seed)
    dsc = bootstrap_ci(df["dsc_ellipse_pct"], n_boot=n_boot, seed=seed)
    rel = bootstrap_ci(df["rel_err_pct"], n_boot=n_boot, seed=seed)
    ba = bland_altman(df["pred_hc_mm"], df["gt_hc_mm"])
    return {
        "model": label,
        "n_images": int(len(df)),
        "ad_mean_mm": round(ad["estimate"], 3),
        "ad_ci95_low_mm": round(ad["ci_low"], 3),
        "ad_ci95_high_mm": round(ad["ci_high"], 3),
        "md_mean_mm": round(md["estimate"], 3),
        "md_ci95_low_mm": round(md["ci_low"], 3),
        "md_ci95_high_mm": round(md["ci_high"], 3),
        "dsc_ellipse_mean_pct": round(dsc["estimate"], 3),
        "dsc_ci95_low_pct": round(dsc["ci_low"], 3),
        "dsc_ci95_high_pct": round(dsc["ci_high"], 3),
        "rel_err_mean_pct": round(rel["estimate"], 3),
        "rel_err_ci95_low_pct": round(rel["ci_low"], 3),
        "rel_err_ci95_high_pct": round(rel["ci_high"], 3),
        "ba_bias_mm": round(ba["bias_mm"], 3),
        "ba_loa_low_mm": round(ba["loa_low_mm"], 3),
        "ba_loa_high_mm": round(ba["loa_high_mm"], 3),
        "ba_prop_slope_mm_per_100mm": round(100.0 * ba["prop_bias_slope_mm_per_mm"], 3),
        "ba_prop_p": round(ba["prop_bias_p"], 4),
        f"n_ad_gt_{failure_ad_mm:g}mm": int((df["ad_mm"] > failure_ad_mm).sum()),
        "n_rel_err_gt_3pct": int((df["rel_err_pct"] > 3.0).sum()),
        "n_dsc_lt_90pct": int((df["dsc_ellipse_pct"] < 90.0).sum()),
    }


def paired_wilcoxon_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    label_a: str,
    label_b: str,
    metrics: Sequence[str] = ("ad_mm", "dsc_ellipse_pct", "hd_ellipse_mm"),
    exclude_filenames: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank test per metric, matching images by filename.

    A paired test is required because both models are evaluated on the *same* images.
    """
    merged = df_a.merge(df_b, on="filename", suffixes=("_a", "_b"))
    if exclude_filenames:
        merged = merged[~merged["filename"].isin(list(exclude_filenames))]
    rows = []
    for metric in metrics:
        a = merged[f"{metric}_a"].to_numpy(dtype=np.float64)
        b = merged[f"{metric}_b"].to_numpy(dtype=np.float64)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        diff = a - b
        if np.allclose(diff, 0.0):
            stat, p = float("nan"), 1.0
        else:
            res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            stat, p = float(res.statistic), float(res.pvalue)
        rows.append(
            {
                "model_a": label_a,
                "model_b": label_b,
                "metric": metric,
                "n_pairs": int(a.size),
                "excluded": ",".join(exclude_filenames) if exclude_filenames else "",
                "mean_a": round(float(a.mean()), 3),
                "mean_b": round(float(b.mean()), 3),
                "median_diff_a_minus_b": round(float(np.median(diff)), 3),
                "n_a_better": int((diff < 0).sum()) if metric != "dsc_ellipse_pct" else int((diff > 0).sum()),
                "wilcoxon_stat": stat,
                "p_value": p,
            }
        )
    return pd.DataFrame(rows)
