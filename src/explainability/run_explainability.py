"""Phase 3 explainability figures: Seg-Grad-CAM (mask + boundary targets) and HC occlusion maps.

Runs AFTER the final test evaluation (it only explains the frozen model; nothing is tuned here).

Outputs
    reports/figures/phase3_gradcam_<label>.png        good cases vs failed cases, one row each
    reports/figures/phase3_occlusion_<label>.png       occlusion |delta HC| maps for the same cases
    reports/phase3_gradcam_energy_<label>.csv         per-image share of CAM energy inside the
                                                       head region (GT bounding box + 20 %)

Usage:
    python src/explainability/run_explainability.py --checkpoint p3_e1_resnet34_pre_s42.pt \
        --label phase3_final --threshold 0.5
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

from src.config import COL_FILENAME, COL_PIXEL_SIZE, FIGURES_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.evaluation.pixel_metrics import head_band_mask
from src.explainability.gradcam import SegGradCAM, cam_energy_inside, default_target_layers, occlusion_hc_sensitivity
from src.models.trainer import CHECKPOINTS_DIR, load_trained_model


def load_inputs(meta_row, in_h, in_w):
    img = cv2.imread(str(PROCESSED_DATA_DIR / meta_row["raw_norm_relpath"]), cv2.IMREAD_GRAYSCALE)
    img_net = cv2.resize(img, (in_w, in_h), interpolation=cv2.INTER_AREA)
    gt = cv2.imread(str(INTERIM_DATA_DIR / "masks" / meta_row["mask_filename"]), cv2.IMREAD_GRAYSCALE) > 127
    gt_net = cv2.resize(gt.astype(np.uint8), (in_w, in_h), interpolation=cv2.INTER_NEAREST) > 0
    return img_net, gt_net


def pick_cases(pred_df: pd.DataFrame, n_good: int = 3, n_bad: int = 4):
    """Good = lowest AD in each trimester; bad = largest AD overall (failure cases)."""
    good = []
    for _, sub in pred_df.groupby("trimester"):
        good.append(sub.sort_values("ad_mm").iloc[0][COL_FILENAME])
    bad = pred_df.sort_values("ad_mm", ascending=False)[COL_FILENAME].head(n_bad).tolist()
    return good[:n_good], bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True, help="label used in test_biometric_predictions_<label>.csv")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--layer", default=None, help="Grad-CAM layer (default: architecture-specific)")
    ap.add_argument("--no-occlusion", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(42)
    model, ckpt = load_trained_model(CHECKPOINTS_DIR / a.checkpoint, device=torch.device("cpu"))
    model.eval()
    cfg = ckpt["config"]
    in_h, in_w = int(cfg["input_height"]), int(cfg["input_width"])
    layers = default_target_layers(model)
    layer = a.layer or layers[0]

    meta = pd.read_csv(PROCESSED_DATA_DIR / "processed_metadata.csv").set_index(COL_FILENAME)
    pred_df = pd.read_csv(REPORTS_DIR / f"test_biometric_predictions_{a.label}.csv")
    good, bad = pick_cases(pred_df)

    # ---- 1) quantitative summary on every test image: share of CAM energy in the head region
    cam_obj = SegGradCAM(model, layer)
    rows = []
    for fname in pred_df[COL_FILENAME]:
        img_net, gt_net = load_inputs(meta.loc[fname], in_h, in_w)
        x = torch.from_numpy(img_net.astype(np.float32) / 255.0)[None, None]
        cam_m, _ = cam_obj(x, target="mask", threshold=a.threshold)
        cam_b, _ = cam_obj(x, target="boundary", threshold=a.threshold)
        band = head_band_mask(gt_net, margin=0.2)
        rows.append(
            {
                COL_FILENAME: fname,
                "cam_mask_energy_in_head_region": round(cam_energy_inside(cam_m, band), 4),
                "cam_boundary_energy_in_head_region": round(cam_energy_inside(cam_b, band), 4),
                "head_region_area_fraction": round(float(band.mean()), 4),
            }
        )
    energy = pd.DataFrame(rows).merge(pred_df[[COL_FILENAME, "ad_mm", "trimester"]], on=COL_FILENAME)
    energy["failure_ad_gt_5mm"] = energy["ad_mm"] > 5.0
    energy.to_csv(REPORTS_DIR / f"phase3_gradcam_energy_{a.label}.csv", index=False)
    print(energy.groupby("failure_ad_gt_5mm")[
        ["cam_mask_energy_in_head_region", "cam_boundary_energy_in_head_region", "head_region_area_fraction"]
    ].mean())

    # ---- 2) qualitative figure: good vs failed cases
    cases = [(f, "good") for f in good] + [(f, "failure") for f in bad]
    fig, axes = plt.subplots(len(cases), 4, figsize=(16, 3.3 * len(cases)))
    occl = {}
    for r, (fname, kind) in enumerate(cases):
        row = meta.loc[fname]
        img_net, gt_net = load_inputs(row, in_h, in_w)
        x = torch.from_numpy(img_net.astype(np.float32) / 255.0)[None, None]
        cam_m, prob = cam_obj(x, target="mask", threshold=a.threshold)
        cam_b, _ = cam_obj(x, target="boundary", threshold=a.threshold)
        p = pred_df.set_index(COL_FILENAME).loc[fname]
        axes[r, 0].imshow(img_net, cmap="gray")
        axes[r, 0].contour(gt_net, levels=[0.5], colors="#00e676", linewidths=1.3)
        axes[r, 0].contour(prob >= a.threshold, levels=[0.5], colors="#ff1744", linewidths=1.3)
        axes[r, 0].set_ylabel(
            f"{kind.upper()}\n{fname}\nGT {p['gt_hc_mm']:.1f} / pred {p['pred_hc_mm']:.1f} mm\nAD {p['ad_mm']:.2f} mm",
            rotation=0, labelpad=70, va="center", fontsize=8.5,
        )
        axes[r, 1].imshow(prob, cmap="magma", vmin=0, vmax=1)
        for c, (cam, ttl) in enumerate([(cam_m, "Seg-Grad-CAM: head mask"), (cam_b, "Seg-Grad-CAM: boundary")], start=2):
            axes[r, c].imshow(img_net, cmap="gray")
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r, c].contour(gt_net, levels=[0.5], colors="white", linewidths=0.8)
            if r == 0:
                axes[r, c].set_title(ttl, fontweight="bold", fontsize=10)
        if r == 0:
            axes[r, 0].set_title("Image + GT (green) / prediction (red)", fontweight="bold", fontsize=10)
            axes[r, 1].set_title("Predicted probability", fontweight="bold", fontsize=10)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
        if not a.no_occlusion:
            occl[fname] = (img_net, gt_net, occlusion_hc_sensitivity(
                model, img_net, (int(row["orig_height"]), int(row["orig_width"])),
                float(row[COL_PIXEL_SIZE]), threshold=a.threshold, patch=32, stride=16,
            ))
    fig.suptitle(f"Seg-Grad-CAM ({layer}) — {a.label}. Heat shows influence on the output, not clinical correctness.",
                 fontweight="bold")
    plt.tight_layout()
    out1 = FIGURES_DIR / f"phase3_gradcam_{a.label}.png"
    fig.savefig(out1, dpi=120, bbox_inches="tight")
    plt.close(fig)
    cam_obj.remove()
    print("saved", out1)

    if occl:
        n = len(occl)
        cols = 4
        rws = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rws, cols, figsize=(4.4 * cols, 3.3 * rws))
        axes = np.atleast_2d(axes)
        orows = []
        for i, (fname, (img_net, gt_net, res)) in enumerate(occl.items()):
            ax = axes[i // cols, i % cols]
            ax.imshow(img_net, cmap="gray")
            im = ax.imshow(res["heatmap_mm"], cmap="inferno", alpha=0.55, vmin=0)
            ax.contour(gt_net, levels=[0.5], colors="#00e676", linewidths=0.8)
            ax.set_title(f"{fname}\nmax |ΔHC| = {np.nanmax(res['grid']):.1f} mm", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.035)
            band = head_band_mask(gt_net, 0.2)
            heat = res["heatmap_mm"]
            orows.append({COL_FILENAME: fname, "hc_ref_mm": round(res["hc_ref_mm"], 2),
                          "max_abs_delta_hc_mm": round(float(np.nanmax(res["grid"])), 2),
                          "occlusion_energy_in_head_region": round(cam_energy_inside(heat, band), 4)})
        for j in range(n, rws * cols):
            axes[j // cols, j % cols].axis("off")
        fig.suptitle("Occlusion sensitivity: how many mm the measured HC changes when a 32x32 patch is greyed out",
                     fontweight="bold")
        plt.tight_layout()
        out2 = FIGURES_DIR / f"phase3_occlusion_{a.label}.png"
        fig.savefig(out2, dpi=120, bbox_inches="tight")
        plt.close(fig)
        pd.DataFrame(orows).to_csv(REPORTS_DIR / f"phase3_occlusion_{a.label}.csv", index=False)
        print("saved", out2)


if __name__ == "__main__":
    main()
