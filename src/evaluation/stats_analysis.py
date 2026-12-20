"""Paired statistical hypothesis testing (Wilcoxon + 95% bootstrap CIs) for model comparison."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config import RANDOM_SEED


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = RANDOM_SEED,
) -> Tuple[float, float, float]:
    """Compute sample mean and percentile bootstrap (1 - alpha) confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


def _format_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


def compute_paired_statistical_comparison(
    raw_df: pd.DataFrame,
    dsp_df: pd.DataFrame,
    exclude_outlier_filename: str = "10_2HC.png",
    seed: int = RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """Run paired Wilcoxon signed-rank tests and 95% bootstrap CIs for raw_norm vs. despeckled.

    Returns a dict with:
      - 'overall': Full test set (n=153) paired comparison across DSC, AD, MD, HD.
      - 'sensitivity': Same comparison excluding a single failed outlier scan (n=152).
      - 'by_trimester': Proxy-trimester paired comparison on signed error (MD) and AD.
      - 'tolerance': Clinical error tolerance rates (<= 2 mm and <= 5 mm).
    """
    raw = raw_df.sort_values("filename").reset_index(drop=True)
    dsp = dsp_df.sort_values("filename").reset_index(drop=True)
    if not (raw["filename"] == dsp["filename"]).all():
        raise ValueError("Filename alignment mismatch between raw_norm and despeckled CSVs.")

    metrics_spec = [
        ("dsc_ellipse_pct", "Ellipse Dice (%)"),
        ("ad_mm", "Absolute HC error (mm)"),
        ("md_mm", "Signed HC error (mm)"),
        ("hd_ellipse_mm", "Hausdorff distance (mm)"),
    ]

    overall_rows = []
    for col, label in metrics_spec:
        r_m, r_lo, r_hi = bootstrap_mean_ci(raw[col].values, seed=seed)
        d_m, d_lo, d_hi = bootstrap_mean_ci(dsp[col].values, seed=seed + 1)
        diff = dsp[col].values - raw[col].values
        dm, dlo, dhi = bootstrap_mean_ci(diff, seed=seed + 2)
        _, p_val = wilcoxon(diff)
        overall_rows.append(
            {
                "metric": label,
                "n": len(raw),
                "raw_norm_mean": round(r_m, 2),
                "raw_norm_ci95": f"{r_lo:.2f} to {r_hi:.2f}",
                "despeckled_mean": round(d_m, 2),
                "despeckled_ci95": f"{d_lo:.2f} to {d_hi:.2f}",
                "diff_dsp_minus_raw": round(dm, 2),
                "diff_ci95": f"{dlo:+.2f} to {dhi:+.2f}",
                "wilcoxon_p": float(p_val),
                "p_formatted": _format_p(float(p_val)),
            }
        )

    mask_sens = raw["filename"] != exclude_outlier_filename
    sens_rows = []
    for col, label in metrics_spec[:3]:
        diff = dsp.loc[mask_sens, col].values - raw.loc[mask_sens, col].values
        dm, dlo, dhi = bootstrap_mean_ci(diff, seed=seed + 3)
        _, p_val = wilcoxon(diff)
        sens_rows.append(
            {
                "excluded_scan": exclude_outlier_filename,
                "metric": label,
                "n": int(mask_sens.sum()),
                "diff_dsp_minus_raw": round(dm, 2),
                "diff_ci95": f"{dlo:+.2f} to {dhi:+.2f}",
                "wilcoxon_p": float(p_val),
                "p_formatted": _format_p(float(p_val)),
            }
        )

    tri_order = [
        "1st Trimester (<100 mm)",
        "2nd Trimester (100-250 mm)",
        "3rd Trimester (>250 mm)",
    ]
    tri_rows = []
    for tri in tri_order:
        tm = raw["trimester"] == tri
        diff_md = dsp.loc[tm, "md_mm"].values - raw.loc[tm, "md_mm"].values
        diff_ad = dsp.loc[tm, "ad_mm"].values - raw.loc[tm, "ad_mm"].values
        _, p_md = wilcoxon(diff_md)
        _, p_ad = wilcoxon(diff_ad)
        tri_rows.append(
            {
                "trimester_proxy": tri,
                "n": int(tm.sum()),
                "raw_md_mm": round(float(raw.loc[tm, "md_mm"].mean()), 2),
                "dsp_md_mm": round(float(dsp.loc[tm, "md_mm"].mean()), 2),
                "md_diff_mm": round(float(diff_md.mean()), 2),
                "md_wilcoxon_p": _format_p(float(p_md)),
                "raw_ad_mm": round(float(raw.loc[tm, "ad_mm"].mean()), 2),
                "dsp_ad_mm": round(float(dsp.loc[tm, "ad_mm"].mean()), 2),
                "ad_diff_mm": round(float(diff_ad.mean()), 2),
                "ad_wilcoxon_p": _format_p(float(p_ad)),
            }
        )

    tol_rows = []
    for arm_name, df in (("raw_norm", raw), ("despeckled", dsp)):
        n = len(df)
        within_2 = int((df["ad_mm"] <= 2.0).sum())
        within_5 = int((df["ad_mm"] <= 5.0).sum())
        tol_rows.append(
            {
                "image_arm": arm_name,
                "n_images": n,
                "within_2mm_count": within_2,
                "within_2mm_pct": round(100.0 * within_2 / n, 1),
                "within_5mm_count": within_5,
                "within_5mm_pct": round(100.0 * within_5 / n, 1),
            }
        )

    return {
        "overall": pd.DataFrame(overall_rows),
        "sensitivity": pd.DataFrame(sens_rows),
        "by_trimester": pd.DataFrame(tri_rows),
        "tolerance": pd.DataFrame(tol_rows),
    }
