"""Phase 3 training CLI: train one experiment and log it to reports/phase3_training_runs.csv.

Every run gets its own checkpoint name (``checkpoints/<run_name>.pt``) so a new run can never
silently overwrite the model behind existing results (the Phase 2 baseline files are untouched).

Examples (from the repository root):
    # E1: transfer learning, ResNet-34 encoder pretrained on ImageNet, full 256x384 input
    python src/models/run_phase3_training.py --arch resnet34_unet --pretrained --height 256 --width 384 \
        --epochs 15 --lr 5e-4 --batch-size 8 --pos-weight 1.0 --amp --seed 42 --run-name p3_e1_resnet34_pre_s42
    # E2: same network trained from scratch (isolates the effect of pre-training)
    python src/models/run_phase3_training.py --arch resnet34_unet --no-pretrained ... --run-name p3_e2_resnet34_scratch_s42
    # E3: Phase 2 U-Net at the full 256x384 resolution with pos_weight 1 (isolates resolution)
    python src/models/run_phase3_training.py --arch baseline_unet --height 256 --width 384 --epochs 18 \
        --lr 2e-3 --batch-size 16 --pos-weight 1.0 --seed 42 --run-name p3_e3_unet256_s42
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch

from src.config import RANDOM_SEED, REPORTS_DIR
from src.models.trainer import TrainConfig, count_parameters, train_baseline_model


def main() -> None:
    p = argparse.ArgumentParser(description="Train one Phase 3 experiment.")
    p.add_argument("--arch", default="resnet34_unet", choices=["resnet34_unet", "baseline_unet"])
    p.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--arm", default="raw_norm", choices=["raw_norm", "despeckled"])
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--base-channels", type=int, default=8, help="baseline_unet only")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--pos-weight", type=float, default=None, help="None = train-mask ratio (2.269)")
    p.add_argument("--amp", action="store_true", help="Mixed precision (fp16 on GPU, bf16 on CPU)")
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    p.add_argument("--run-name", required=True)
    a = p.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)

    cfg = TrainConfig(
        image_arm=a.arm,
        input_height=a.height,
        input_width=a.width,
        base_channels=a.base_channels,
        batch_size=a.batch_size,
        epochs=a.epochs,
        learning_rate=a.lr,
        early_stopping_patience=a.patience,
        seed=a.seed,
        architecture=a.arch,
        encoder_pretrained=a.pretrained,
        pos_weight_override=a.pos_weight,
        amp=a.amp,
        run_name=a.run_name,
    )
    t0 = time.perf_counter()
    model, hdf, ckpt_path = train_baseline_model(cfg)
    minutes = (time.perf_counter() - t0) / 60.0

    best = hdf.loc[hdf["val_dice"].idxmax()]
    row = {
        "run_name": a.run_name,
        "architecture": a.arch,
        "pretrained": a.pretrained if a.arch == "resnet34_unet" else None,
        "input": f"{a.height}x{a.width}",
        "pos_weight": a.pos_weight if a.pos_weight is not None else "train_ratio",
        "epochs": a.epochs,
        "lr": a.lr,
        "batch_size": a.batch_size,
        "amp": a.amp,
        "seed": a.seed,
        "params": count_parameters(model),
        "best_epoch": int(best["epoch"]),
        "best_val_dice_pct": round(float(best["val_dice"]) * 100.0, 2),
        "best_val_iou_pct": round(float(best["val_iou"]) * 100.0, 2),
        "train_minutes": round(minutes, 1),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "checkpoint": ckpt_path.name,
    }
    log = REPORTS_DIR / "phase3_training_runs.csv"
    df = pd.read_csv(log) if log.is_file() else pd.DataFrame()
    df = df[df.get("run_name", pd.Series(dtype=str)) != a.run_name] if not df.empty else df
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(log, index=False)
    print("Logged:", row)


if __name__ == "__main__":
    main()
