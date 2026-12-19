"""Phase 3: model selection on VALIDATION, then one final evaluation on the held-out TEST split.

Two sub-commands keep the protocol honest:

``select``  (validation only)
    For every candidate model, predicts the validation probability maps, calibrates the
    probability threshold on validation (same sweep as Phase 2) and records the validation
    mean AD at the selected threshold. Writes ``reports/phase3_val_model_selection.csv``.
    The final model is the one with the lowest validation AD. The test set is not touched.

``test``  (run once, after the choice is frozen)
    Evaluates the frozen models on the TEST split with the Phase 2 metrics, using the threshold
    chosen on validation (read from ``val_threshold_selection_<tag>.json``). Writes per-image
    CSVs with new labels so the Phase 2 baseline files are never overwritten:
        reports/test_biometric_predictions_<label>.csv
        reports/test_pixel_metrics_per_image_<label>.csv
        reports/phase3_test_summary.csv  (+ pixel summary and trimester tables)

A "model" is given as ``label=ckpt1.pt[,ckpt2.pt,...]``; several checkpoints are averaged
(probability-level ensemble). The input images (raw_norm or despeckled) follow each
checkpoint's saved training config.

Usage (from the repository root):
    python src/evaluation/run_phase3_evaluation.py select \
        --models p3_e1=p3_e1_resnet34_pre_s42.pt p3_e3=p3_e3_unet256_s42.pt
    python src/evaluation/run_phase3_evaluation.py test \
        --models raw_norm=baseline_unet_raw_norm.pt phase3_final=p3_e1_resnet34_pre_s42.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import COL_FILENAME, COL_PIXEL_SIZE, REPORTS_DIR
from src.evaluation.biometric_metrics import (
    assign_trimester_group,
    compute_sample_biometric_metrics,
    summarize_biometric_results,
    summarize_by_trimester,
)
from src.evaluation.pixel_metrics import PixelEvalResult, per_image_pixel_metrics, results_to_dataframe
from src.postprocessing.ellipse_fitting import fit_ellipse_and_measure_hc
from src.postprocessing.threshold_calibration import predict_native_probabilities, run_calibration


def parse_models(specs: Sequence[str]) -> Dict[str, List[str]]:
    """``["a=x.pt,y.pt", "b=z.pt"]`` -> ``{"a": ["x.pt", "y.pt"], "b": ["z.pt"]}``."""
    out: Dict[str, List[str]] = {}
    for spec in specs:
        label, _, ckpts = spec.partition("=")
        if not ckpts:
            raise ValueError(f"Model spec must be label=ckpt[,ckpt...], got '{spec}'")
        out[label] = [c.strip() for c in ckpts.split(",") if c.strip()]
    return out


def _image_arm_of(checkpoint_name: str) -> str:
    """Input image arm (raw_norm / despeckled) stored in the checkpoint's training config."""
    import torch

    from src.models.trainer import CHECKPOINTS_DIR

    ckpt = torch.load(CHECKPOINTS_DIR / checkpoint_name, map_location="cpu", weights_only=False)
    return str(ckpt["config"].get("image_arm", "raw_norm"))


def ensemble_cases(checkpoints: Sequence[str], split: str, allow_test: bool = False) -> List[Dict[str, object]]:
    """Native-resolution probability maps averaged over ``checkpoints`` (one model = no averaging)."""
    base = None
    for i, ckpt in enumerate(checkpoints):
        print(f"    predicting {split} with {ckpt} ({i + 1}/{len(checkpoints)})")
        cases = predict_native_probabilities(
            _image_arm_of(ckpt), split=split, checkpoint_name=ckpt, allow_test=allow_test
        )
        if base is None:
            base = cases
            for c in base:
                c["prob"] = np.asarray(c["prob"], dtype=np.float32)
        else:
            for b, c in zip(base, cases):
                assert b["filename"] == c["filename"]
                b["prob"] += np.asarray(c["prob"], dtype=np.float32)
    for c in base:
        c["prob"] = (c["prob"] / len(checkpoints)).astype(np.float16)
    return base


def biometric_df_from_cases(
    cases: Sequence[Dict[str, object]], threshold: float, exclude_border_points: bool = False
) -> pd.DataFrame:
    """Same columns as ``run_postprocessing.evaluate_arm_biometrics`` (+ ellipse geometry)."""
    rows = []
    for c in cases:
        prob = np.asarray(c["prob"], dtype=np.float32)
        ps = float(c["pixel_size_mm"])
        gt_hc = float(c["gt_hc_mm"])
        meas = fit_ellipse_and_measure_hc(
            prob,
            pixel_size_x_mm=ps,
            pixel_size_y_mm=ps,
            threshold=threshold,
            morph_close_kernel=7,
            exclude_border_points=exclude_border_points,
        )
        metrics = compute_sample_biometric_metrics(
            pred_clean_mask=meas.clean_mask,
            pred_ellipse_mask=meas.ellipse_mask,
            gt_mask=c["gt_mask"],
            pred_hc_mm=meas.hc_mm,
            gt_hc_mm=gt_hc,
            pixel_size_x_mm=ps,
            pixel_size_y_mm=ps,
        )
        rows.append(
            {
                COL_FILENAME: c["filename"],
                "mask_filename": c["mask_filename"],
                "exam_group_id": c["exam_group_id"],
                "trimester": assign_trimester_group(gt_hc),
                "orig_width": prob.shape[1],
                "orig_height": prob.shape[0],
                COL_PIXEL_SIZE: ps,
                "gt_hc_mm": gt_hc,
                "pred_hc_mm": round(meas.hc_mm, 3),
                "semi_major_mm": round(meas.semi_major_mm, 3),
                "semi_minor_mm": round(meas.semi_minor_mm, 3),
                "ellipse_fit_ok": bool(meas.success),
                "n_components_raw": _n_components(prob, threshold),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def _n_components(prob: np.ndarray, threshold: float) -> int:
    """Number of connected blobs before 'keep largest component' (false-positive indicator)."""
    import cv2

    n, _ = cv2.connectedComponents((prob >= threshold).astype(np.uint8))
    return int(n - 1)


def pixel_result_from_cases(
    cases: Sequence[Dict[str, object]], label: str, threshold: float, band_margin: float = 0.2, n_roc_bins: int = 2000
) -> PixelEvalResult:
    """Pooled pixel metrics + streaming ROC/AUC, identical maths to ``evaluate_arm_pixel_metrics``."""
    tn = fp = fn = tp = band_tn = band_fp = 0
    rows = []
    edges = np.linspace(0.0, 1.0, n_roc_bins + 1)
    pos_hist = np.zeros(n_roc_bins, dtype=np.int64)
    neg_hist = np.zeros(n_roc_bins, dtype=np.int64)
    for c in cases:
        prob = np.clip(np.asarray(c["prob"], dtype=np.float32), 0.0, 1.0)
        gt = np.asarray(c["gt_mask"]).astype(bool)
        m = per_image_pixel_metrics(prob >= threshold, gt, band_margin=band_margin)
        tp += m["tp"]
        tn += m["tn"]
        fp += m["fp"]
        fn += m["fn"]
        band_tn += m["band_tn"]
        band_fp += m["band_fp"]
        ph = np.histogram(prob[gt], bins=edges)[0]
        nh = np.histogram(prob[~gt], bins=edges)[0]
        rows.append({"filename": c["filename"], **m, "auc_roc": _auc_from_hist(ph, nh)})
        pos_hist += ph
        neg_hist += nh
    tpr = np.concatenate([[0], np.cumsum(pos_hist[::-1])]) / max(int(pos_hist.sum()), 1)
    fpr = np.concatenate([[0], np.cumsum(neg_hist[::-1])]) / max(int(neg_hist.sum()), 1)
    return PixelEvalResult(
        arm=label,
        n_images=len(cases),
        total_pixels=tp + tn + fp + fn,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        sensitivity=tp / max(tp + fn, 1),
        specificity=tn / max(tn + fp, 1),
        precision=tp / max(tp + fp, 1),
        f1_score=2 * tp / max(2 * tp + fp + fn, 1),
        accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
        auc_roc=float(np.trapezoid(tpr, fpr)),
        fpr=fpr,
        tpr=tpr,
        band_tn=band_tn,
        band_fp=band_fp,
        band_specificity=band_tn / max(band_tn + band_fp, 1),
        band_margin=band_margin,
        per_image_df=pd.DataFrame(rows),
    )


def _auc_from_hist(pos_hist: np.ndarray, neg_hist: np.ndarray) -> float:
    """AUC from probability histograms (same streaming method as the pooled AUC)."""
    if pos_hist.sum() == 0 or neg_hist.sum() == 0:
        return float("nan")
    tpr = np.concatenate([[0], np.cumsum(pos_hist[::-1])]) / pos_hist.sum()
    fpr = np.concatenate([[0], np.cumsum(neg_hist[::-1])]) / neg_hist.sum()
    return float(np.trapezoid(tpr, fpr))


def run_select(models: Dict[str, List[str]], reports_dir: Path = REPORTS_DIR) -> pd.DataFrame:
    """Validation-only: calibrate the threshold for every candidate and rank by validation AD."""
    rows = []
    for label, ckpts in models.items():
        print(f"\n=== [select] {label}: {ckpts} ===")
        cases = ensemble_cases(ckpts, split="val")
        sel = run_calibration(arm=_image_arm_of(ckpts[0]), checkpoint_name=ckpts[0], cases=cases, tag=label)
        val_dice_default = float(
            np.mean(biometric_df_from_cases(cases, 0.5)["dsc_clean_pct"])
        )
        rows.append(
            {
                "model": label,
                "checkpoints": ",".join(ckpts),
                "val_ad_mm_at_0.5": sel.get("val_ad_mean_mm_at_default"),
                "val_md_mm_at_0.5": sel.get("val_md_mean_mm_at_default"),
                "val_dsc_clean_pct_at_0.5": round(val_dice_default, 3),
                "selected_threshold": sel["threshold"],
                "selected_exclude_border": sel["exclude_border_points"],
                "val_ad_mm_selected": sel["val_ad_mean_mm"],
                "val_md_mm_selected": sel["val_md_mean_mm"],
                "val_dsc_ellipse_pct_selected": sel["val_dsc_ellipse_mean_pct"],
                "val_n_ad_gt_5mm_selected": sel["val_n_ad_gt_5mm"],
            }
        )
    new = pd.DataFrame(rows)
    out = reports_dir / "phase3_val_model_selection.csv"
    if out.is_file():  # keep earlier candidates, replace rows with the same label
        old = pd.read_csv(out)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    new = new.sort_values("val_ad_mm_selected").reset_index(drop=True)
    new.to_csv(out, index=False)
    print("\nValidation model ranking (lower AD is better):")
    print(new.to_string(index=False))
    return new


def _threshold_for(label: str, override: float | None, reports_dir: Path) -> Tuple[float, bool]:
    if override is not None:
        return float(override), False
    path = reports_dir / f"val_threshold_selection_{label}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run 'select' first or pass label:threshold.")
    sel = json.loads(path.read_text(encoding="utf-8"))
    return float(sel["threshold"]), bool(sel["exclude_border_points"])


def run_test(
    models: Dict[str, List[str]],
    thresholds: Dict[str, float],
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Final, single evaluation on the TEST split with frozen models and validation thresholds."""
    summaries, pixel_results, trimester = [], {}, []
    for label, ckpts in models.items():
        thr, excl = _threshold_for(label, thresholds.get(label), reports_dir)
        print(f"\n=== [test] {label}: {ckpts} | threshold={thr} (chosen on validation) ===")
        cases = ensemble_cases(ckpts, split="test", allow_test=True)
        bio = biometric_df_from_cases(cases, thr, excl)
        bio.to_csv(reports_dir / f"test_biometric_predictions_{label}.csv", index=False)
        pix = pixel_result_from_cases(cases, label, thr)
        pix.per_image_df.to_csv(reports_dir / f"test_pixel_metrics_per_image_{label}.csv", index=False)
        pixel_results[label] = pix
        s = summarize_biometric_results(bio, label)
        s.update({"checkpoints": ",".join(ckpts), "threshold": thr})
        summaries.append(s)
        trimester.append(summarize_by_trimester(bio, label))
        del cases
    summary = pd.DataFrame(summaries)
    _merge_write(summary, reports_dir / "phase3_test_summary.csv")
    _merge_write(results_to_dataframe(pixel_results), reports_dir / "phase3_test_pixel_summary.csv", key=None)
    _merge_write(pd.concat(trimester, ignore_index=True), reports_dir / "phase3_test_by_trimester.csv")
    print(summary.to_string(index=False))
    return summary


def _merge_write(new: pd.DataFrame, path: Path, key: str | None = "model") -> None:
    """Append/replace rows by model label so separate test runs accumulate in one table."""
    if key is None:
        key = next((k for k in ("model", "image_arm", "arm") if k in new.columns), new.columns[0])
    if path.is_file():
        old = pd.read_csv(path)
        if key in old.columns:
            new = pd.concat([old[~old[key].isin(new[key])], new], ignore_index=True)
    new.to_csv(path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select", "test"])
    ap.add_argument("--models", nargs="+", required=True, help="label=ckpt[,ckpt...]")
    ap.add_argument(
        "--fixed-threshold",
        nargs="*",
        default=[],
        help="label:threshold to force a threshold for a test run (e.g. raw_norm_t050:0.5 for the Phase 2 setting).",
    )
    args = ap.parse_args()
    models = parse_models(args.models)
    if args.mode == "select":
        run_select(models)
    else:
        fixed = {k: float(v) for k, v in (s.split(":") for s in args.fixed_threshold)}
        run_test(models, fixed)
