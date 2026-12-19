"""Validation-only calibration of the probability threshold (and optional border-point exclusion).

Why: the Phase 2 baseline over-estimates HC (positive mean difference MD). Training with
``pos_weight > 1`` pushes the 0.5 probability contour slightly outward, which enlarges the
fitted ellipse. Choosing the threshold on the VALIDATION split corrects this without
retraining and without touching the test set.

What it does:
  1. Runs the trained checkpoint once on every validation image and caches the
     native-resolution probability maps.
  2. For each candidate threshold (default 0.30 ... 0.70, step 0.05) and each border option
     (keep / drop contour points on the image border), re-runs the exact Phase 2
     postprocessing chain (close -> fill -> largest CC -> fitEllipse -> Ramanujan HC).
  3. Reports mean AD, mean MD, ellipse DSC and failure counts per setting, picks the setting
     with the lowest mean AD on validation, and saves a table, a JSON file and a figure.

Usage (from the repository root):
    python src/postprocessing/threshold_calibration.py --arm raw_norm
    python src/postprocessing/threshold_calibration.py --arm raw_norm --thresholds 0.4 0.45 0.5 0.55 0.6

The test split is refused on purpose: thresholds must never be chosen on test data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    COL_FILENAME,
    COL_HC_MM,
    COL_PIXEL_SIZE,
    FIGURES_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from src.evaluation.biometric_metrics import assign_trimester_group, dice_coefficient_pct
from src.postprocessing.ellipse_fitting import fit_ellipse_and_measure_hc

DEFAULT_THRESHOLDS = tuple(np.round(np.arange(0.30, 0.701, 0.05), 2))


def predict_native_probabilities(
    image_arm: str,
    split: str = "val",
    checkpoint_name: Optional[str] = None,
    checkpoints_dir: Optional[Path] = None,
    processed_dir: Path = PROCESSED_DATA_DIR,
    interim_dir: Path = INTERIM_DATA_DIR,
    allow_test: bool = False,
) -> List[Dict[str, object]]:
    """Run the checkpoint on one split and return native-resolution probability maps + ground truth.

    Mirrors the inference steps in ``run_postprocessing.evaluate_arm_biometrics`` exactly.
    ``allow_test`` is only set by the final evaluation script; calibration never uses the test split.
    """
    if split == "test" and not allow_test:
        raise ValueError("Threshold calibration must use the validation split, never the test split.")

    import torch  # imported here so the pure sweep functions below work without PyTorch

    from src.models.trainer import CHECKPOINTS_DIR, load_trained_model

    checkpoints_dir = checkpoints_dir or CHECKPOINTS_DIR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoints_dir / (checkpoint_name or f"baseline_unet_{image_arm}.pt")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model, ckpt = load_trained_model(ckpt_path, device=device)
    model.eval()
    cfg = ckpt["config"]
    in_h, in_w = int(cfg["input_height"]), int(cfg["input_width"])

    full_df = pd.read_csv(processed_dir / "processed_metadata.csv")
    split_df = full_df[full_df["split"] == split].reset_index(drop=True)
    img_col = "raw_norm_relpath" if image_arm == "raw_norm" else "despeckled_relpath"

    cases = []
    with torch.no_grad():
        for _, row in split_df.iterrows():
            img_proc = cv2.imread(str(processed_dir / row[img_col]), cv2.IMREAD_GRAYSCALE)
            img_net = cv2.resize(img_proc, (in_w, in_h), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(img_net.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
            prob_net = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            orig_w, orig_h = int(row["orig_width"]), int(row["orig_height"])
            prob_native = cv2.resize(prob_net, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            gt_native = (
                cv2.imread(str(interim_dir / "masks" / row["mask_filename"]), cv2.IMREAD_GRAYSCALE) > 127
            ).astype(np.uint8)
            cases.append(
                {
                    "filename": row[COL_FILENAME],
                    "mask_filename": row["mask_filename"],
                    "exam_group_id": int(row["exam_group_id"]),
                    "prob": prob_native.astype(np.float16),  # halves memory; ample precision for thresholds
                    "gt_mask": gt_native,
                    "pixel_size_mm": float(row[COL_PIXEL_SIZE]),
                    "gt_hc_mm": float(row[COL_HC_MM]),
                }
            )
    return cases


def sweep_thresholds(
    cases: Sequence[Dict[str, object]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    border_options: Sequence[bool] = (False, True),
    morph_close_kernel: int = 7,
) -> pd.DataFrame:
    """Per-image HC error and ellipse DSC for every (threshold, border option) combination."""
    rows = []
    for exclude_border in border_options:
        for thr in thresholds:
            for case in cases:
                prob = np.asarray(case["prob"], dtype=np.float32)
                meas = fit_ellipse_and_measure_hc(
                    prob,
                    pixel_size_x_mm=case["pixel_size_mm"],
                    threshold=float(thr),
                    morph_close_kernel=morph_close_kernel,
                    exclude_border_points=exclude_border,
                )
                gt_hc = float(case["gt_hc_mm"])
                pred_hc = float(meas.hc_mm) if meas.success else float("nan")
                md = pred_hc - gt_hc
                rows.append(
                    {
                        "threshold": float(thr),
                        "exclude_border_points": bool(exclude_border),
                        "filename": case["filename"],
                        "trimester": assign_trimester_group(gt_hc),
                        "gt_hc_mm": gt_hc,
                        "pred_hc_mm": pred_hc,
                        "md_mm": md,
                        "ad_mm": abs(md),
                        "dsc_ellipse_pct": dice_coefficient_pct(meas.ellipse_mask, case["gt_mask"]),
                        "fit_ok": bool(meas.success),
                    }
                )
    return pd.DataFrame(rows)


def summarize_sweep(per_image_df: pd.DataFrame, failure_ad_mm: float = 5.0) -> pd.DataFrame:
    """Aggregate the per-image sweep into one row per (threshold, border option)."""
    grouped = per_image_df.groupby(["exclude_border_points", "threshold"], sort=True)
    summary = grouped.agg(
        n_images=("filename", "count"),
        n_fit_failed=("fit_ok", lambda s: int((~s).sum())),
        ad_mean_mm=("ad_mm", "mean"),
        ad_median_mm=("ad_mm", "median"),
        md_mean_mm=("md_mm", "mean"),
        dsc_ellipse_mean_pct=("dsc_ellipse_pct", "mean"),
        n_ad_gt_5mm=("ad_mm", lambda s: int((s > failure_ad_mm).sum())),
    ).reset_index()
    return summary.round(4)


def select_setting(summary_df: pd.DataFrame, criterion: str = "ad_mean_mm") -> Dict[str, object]:
    """Pick the setting that minimizes ``criterion`` (mean AD by default; |MD| also supported).

    Ties are broken towards the Phase 2 defaults (threshold closest to 0.5, no border exclusion),
    so a change is only adopted when it actually helps on validation.
    """
    df = summary_df.copy()
    if criterion == "abs_md_mm":
        df["abs_md_mm"] = df["md_mean_mm"].abs()
    df["_dist_default"] = (df["threshold"] - 0.5).abs() + df["exclude_border_points"].astype(float)
    best = df.sort_values([criterion, "_dist_default"]).iloc[0]
    return {
        "criterion": criterion,
        "threshold": float(best["threshold"]),
        "exclude_border_points": bool(best["exclude_border_points"]),
        "val_ad_mean_mm": float(best["ad_mean_mm"]),
        "val_md_mean_mm": float(best["md_mean_mm"]),
        "val_dsc_ellipse_mean_pct": float(best["dsc_ellipse_mean_pct"]),
        "val_n_ad_gt_5mm": int(best["n_ad_gt_5mm"]),
    }


def plot_sweep(summary_df: pd.DataFrame, selection: Dict[str, object], arm: str, save_path: Path) -> Path:
    """Plot mean AD and mean MD versus threshold for both border options."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    styles = {False: ("#2b8cbe", "all contour points"), True: ("#d95f02", "border points dropped")}
    for excl, sub in summary_df.groupby("exclude_border_points"):
        col, lbl = styles[bool(excl)]
        axes[0].plot(sub["threshold"], sub["ad_mean_mm"], "o-", color=col, label=lbl)
        axes[1].plot(sub["threshold"], sub["md_mean_mm"], "o-", color=col, label=lbl)
    for ax in axes:
        ax.axvline(0.5, color="grey", ls=":", lw=1, label="Phase 2 default (0.5)")
        ax.axvline(selection["threshold"], color="black", ls="--", lw=1, label="selected")
        ax.set_xlabel("Probability threshold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean absolute HC error, AD (mm)")
    axes[0].set_title("Validation AD vs threshold (lower is better)", fontweight="bold")
    axes[1].axhline(0.0, color="green", lw=1)
    axes[1].set_ylabel("Mean signed HC error, MD (mm)")
    axes[1].set_title("Validation bias vs threshold (0 = unbiased)", fontweight="bold")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Threshold calibration on the VALIDATION split — {arm}", fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def run_calibration(
    arm: str = "raw_norm",
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    criterion: str = "ad_mean_mm",
    checkpoint_name: Optional[str] = None,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    cases: Optional[List[Dict[str, object]]] = None,
    tag: Optional[str] = None,
) -> Dict[str, object]:
    """Full validation calibration for one arm; writes CSV, JSON and figure to ``reports/``.

    ``cases`` may be passed in (e.g. ensemble-averaged validation probabilities); ``tag`` names
    the output files (default: arm name, or the checkpoint stem).
    """
    print(f"[1/3] Predicting validation probability maps for [{arm}]...")
    if cases is None:
        cases = predict_native_probabilities(arm, split="val", checkpoint_name=checkpoint_name)
    print(f"[2/3] Sweeping {len(thresholds)} thresholds x 2 border options on {len(cases)} validation images...")
    per_image = sweep_thresholds(cases, thresholds=thresholds)
    summary = summarize_sweep(per_image)
    selection = select_setting(summary, criterion=criterion)
    default_row = summary[(summary["threshold"] == 0.5) & (~summary["exclude_border_points"])]
    if not default_row.empty:
        selection["val_ad_mean_mm_at_default"] = float(default_row["ad_mean_mm"].iloc[0])
        selection["val_md_mean_mm_at_default"] = float(default_row["md_mean_mm"].iloc[0])
    selection["arm"] = arm
    selection["checkpoint"] = checkpoint_name or f"baseline_unet_{arm}.pt"
    tag = tag or (arm if checkpoint_name is None else Path(checkpoint_name).stem)
    selection["tag"] = tag
    per_image.to_csv(reports_dir / f"val_threshold_sweep_per_image_{tag}.csv", index=False)
    summary.to_csv(reports_dir / f"val_threshold_sweep_{tag}.csv", index=False)
    with open(reports_dir / f"val_threshold_selection_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
    fig = plot_sweep(summary, selection, tag, figures_dir / f"val_threshold_calibration_{tag}.png")

    print("[3/3] Done.")
    with pd.option_context("display.width", 160):
        print(summary.to_string(index=False))
    print("\nSelected on validation:", json.dumps(selection, indent=2))
    print(f"Saved figure: {fig}")
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate the probability threshold on the validation split.")
    parser.add_argument("--arm", default="raw_norm", choices=["raw_norm", "despeckled"])
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--criterion", default="ad_mean_mm", choices=["ad_mean_mm", "abs_md_mm"])
    parser.add_argument("--checkpoint", default=None, help="Checkpoint filename inside checkpoints/ (optional).")
    parser.add_argument("--tag", default=None, help="Name for the output files (default: arm or checkpoint stem).")
    args = parser.parse_args()
    run_calibration(
        arm=args.arm,
        thresholds=args.thresholds,
        criterion=args.criterion,
        checkpoint_name=args.checkpoint,
        tag=args.tag,
    )
