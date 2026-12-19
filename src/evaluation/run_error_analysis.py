"""Phase 3 error analysis of the final model on the TEST split (no tuning happens here).

A test image is a *failure* if any of the following holds (definitions fixed in Phase 2):
    AD > 5 mm   |   relative HC error > 3 %   |   ellipse DSC < 90 %

For each failure, simple measurable descriptors are computed so that the causes can be grouped
instead of guessed:
    small_head          GT HC < 100 mm (1st trimester: few pixels, thin faint skull)
    touches_border      GT or predicted head touches the image border (clipped skull)
    extra_blobs         >1 connected component before "keep largest" (false-positive tissue)
    over / under        sign of the HC error (outward or inward boundary shift)
    low_skull_contrast  skull ring is not much brighter than the brain inside it
    poor_ellipse_fit    clean mask is not elliptical (DSC clean vs ellipse gap > 2 points)

Outputs
    reports/phase3_error_analysis_<label>.csv       one row per failed test image + descriptors
    reports/phase3_error_categories_<label>.csv     counts per descriptor (failures vs all)
    reports/figures/phase3_failure_cases_<label>.png  image / GT / prediction / ellipse / error

Usage:
    python src/evaluation/run_error_analysis.py --label phase3_final \
        --checkpoints p3_e1_resnet34_pre_s42.pt --threshold 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import COL_FILENAME, COL_PIXEL_SIZE, FIGURES_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_TRAIN_DIR, REPORTS_DIR
from src.models.trainer import CHECKPOINTS_DIR, load_trained_model
from src.postprocessing.ellipse_fitting import fit_ellipse_and_measure_hc


def flag_failures(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rel_err_pct"] = 100.0 * df["ad_mm"] / df["gt_hc_mm"]
    df["fail_ad_gt_5mm"] = df["ad_mm"] > 5.0
    df["fail_rel_gt_3pct"] = df["rel_err_pct"] > 3.0
    df["fail_dsc_lt_90"] = df["dsc_ellipse_pct"] < 90.0
    df["is_failure"] = df[["fail_ad_gt_5mm", "fail_rel_gt_3pct", "fail_dsc_lt_90"]].any(axis=1)
    return df


def skull_contrast(img: np.ndarray, gt: np.ndarray) -> float:
    """Mean brightness of a thin ring on the GT contour divided by the brain interior brightness."""
    gt = gt.astype(np.uint8)
    k = max(3, int(round(0.02 * np.sqrt(gt.sum()))) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ring = (cv2.dilate(gt, ker) - cv2.erode(gt, ker)) > 0
    inner = cv2.erode(gt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5 * k, 5 * k))) > 0
    if inner.sum() == 0 or ring.sum() == 0:
        return float("nan")
    return float(img[ring].mean() / max(img[inner].mean(), 1.0))


def touches_border(mask: np.ndarray, margin: int = 2) -> bool:
    m = mask.astype(bool)
    return bool(m[:margin].any() or m[-margin:].any() or m[:, :margin].any() or m[:, -margin:].any())


@torch.no_grad()
def native_prob(models, meta_row) -> np.ndarray:
    img = cv2.imread(str(PROCESSED_DATA_DIR / meta_row["raw_norm_relpath"]), cv2.IMREAD_GRAYSCALE)
    acc = None
    for model, (in_h, in_w) in models:
        net = cv2.resize(img, (in_w, in_h), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(net.astype(np.float32) / 255.0)[None, None]
        p = torch.sigmoid(model(x))[0, 0].numpy()
        p = cv2.resize(p, (int(meta_row["orig_width"]), int(meta_row["orig_height"])), interpolation=cv2.INTER_LINEAR)
        acc = p if acc is None else acc + p
    return acc / len(models)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-figure-cases", type=int, default=8)
    a = ap.parse_args()

    df = flag_failures(pd.read_csv(REPORTS_DIR / f"test_biometric_predictions_{a.label}.csv"))
    meta = pd.read_csv(PROCESSED_DATA_DIR / "processed_metadata.csv").set_index(COL_FILENAME)
    models = []
    for ck in a.checkpoints:
        m, c = load_trained_model(CHECKPOINTS_DIR / ck, device=torch.device("cpu"))
        m.eval()
        models.append((m, (int(c["config"]["input_height"]), int(c["config"]["input_width"]))))

    # descriptors for every test image (so failure rates can be compared with the whole set)
    desc, cache = [], {}
    for _, r in df.iterrows():
        row = meta.loc[r[COL_FILENAME]]
        raw = cv2.imread(str(RAW_TRAIN_DIR / r[COL_FILENAME]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(INTERIM_DATA_DIR / "masks" / row["mask_filename"]), cv2.IMREAD_GRAYSCALE) > 127
        d = {
            COL_FILENAME: r[COL_FILENAME],
            "small_head": r["gt_hc_mm"] < 100.0,
            "touches_border_gt": touches_border(gt),
            "extra_blobs": r.get("n_components_raw", 1) > 1,
            "skull_contrast": round(skull_contrast(raw, gt), 3),
            "ellipse_fit_gap": round(float(r["dsc_ellipse_pct"] - r["dsc_clean_pct"]), 3),
        }
        if r["is_failure"]:
            prob = native_prob(models, row)
            meas = fit_ellipse_and_measure_hc(prob, pixel_size_x_mm=float(row[COL_PIXEL_SIZE]),
                                              threshold=a.threshold, morph_close_kernel=7)
            d["touches_border_pred"] = touches_border(meas.clean_mask)
            cache[r[COL_FILENAME]] = (raw, gt, prob, meas)
        desc.append(d)
    desc = pd.DataFrame(desc)
    full = df.merge(desc, on=COL_FILENAME)
    low_c = full["skull_contrast"].quantile(0.25)  # bottom quartile of the whole test set
    full["low_skull_contrast"] = full["skull_contrast"] <= low_c
    full["poor_ellipse_fit"] = full["ellipse_fit_gap"].abs() > 2.0
    full["over_estimate"] = full["md_mm"] > 0
    full["touches_border"] = full["touches_border_gt"] | full.get("touches_border_pred", False).fillna(False)

    fails = full[full["is_failure"]].sort_values("ad_mm", ascending=False)
    keep = [COL_FILENAME, "trimester", "gt_hc_mm", "pred_hc_mm", "md_mm", "ad_mm", "rel_err_pct",
            "dsc_ellipse_pct", "dsc_clean_pct", "hd_ellipse_mm", "fail_ad_gt_5mm", "fail_rel_gt_3pct",
            "fail_dsc_lt_90", "small_head", "touches_border", "extra_blobs", "skull_contrast",
            "low_skull_contrast", "poor_ellipse_fit", "over_estimate"]
    fails[keep].round(3).to_csv(REPORTS_DIR / f"phase3_error_analysis_{a.label}.csv", index=False)

    cats = ["small_head", "touches_border", "extra_blobs", "low_skull_contrast", "poor_ellipse_fit", "over_estimate"]
    rows = []
    for c in cats:
        rows.append({"descriptor": c,
                     "n_failures_with": int(fails[c].sum()), "pct_of_failures": round(100 * fails[c].mean(), 1),
                     "pct_of_all_test": round(100 * full[c].mean(), 1)})
    cat_df = pd.DataFrame(rows)
    cat_df.attrs["n_failures"] = len(fails)
    cat_df.to_csv(REPORTS_DIR / f"phase3_error_categories_{a.label}.csv", index=False)
    print(f"{len(fails)} failures out of {len(full)} test images")
    print(cat_df.to_string(index=False))

    # figure
    show = fails.head(a.max_figure_cases)
    if len(show):
        fig, axes = plt.subplots(len(show), 3, figsize=(14, 3.4 * len(show)))
        axes = np.atleast_2d(axes)
        for i, (_, r) in enumerate(show.iterrows()):
            raw, gt, prob, meas = cache[r[COL_FILENAME]]
            axes[i, 0].imshow(raw, cmap="gray")
            axes[i, 0].set_ylabel(f"{r[COL_FILENAME]}\n{r['trimester'].split(' (')[0]}", rotation=0,
                                  labelpad=50, va="center", fontsize=9)
            axes[i, 1].imshow(raw, cmap="gray")
            axes[i, 1].contour(gt, levels=[0.5], colors="#00e676", linewidths=1.2)
            axes[i, 1].contour(meas.clean_mask, levels=[0.5], colors="#ff1744", linewidths=1.0)
            axes[i, 1].contour(meas.ellipse_mask, levels=[0.5], colors="#ffd600", linewidths=1.0, linestyles="--")
            axes[i, 2].imshow(prob, cmap="magma", vmin=0, vmax=1)
            tags = [c for c in cats if bool(r[c])]
            axes[i, 2].set_title(
                f"GT {r['gt_hc_mm']:.1f} | pred {r['pred_hc_mm']:.1f} mm | error {r['md_mm']:+.1f} mm "
                f"({r['rel_err_pct']:.1f}%) | DSC {r['dsc_ellipse_pct']:.1f}%\n{', '.join(tags)}", fontsize=8.5)
            for ax in axes[i]:
                ax.set_xticks([])
                ax.set_yticks([])
        axes[0, 0].set_title("Ultrasound", fontweight="bold")
        axes[0, 1].set_title("GT (green) / mask (red) / fitted ellipse (yellow)", fontweight="bold")
        fig.suptitle(f"Largest test-set failures — {a.label}", fontweight="bold")
        plt.tight_layout()
        out = FIGURES_DIR / f"phase3_failure_cases_{a.label}.png"
        fig.savefig(out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
