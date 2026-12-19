# Obstetric Ultrasound Segmentation and Fetal Head Circumference (HC) Measurement

**Course:** SBES426 — Medical Pattern Recognition (Cairo University, Faculty of Engineering, Fall 2026)  
**Team:** Team 2 — Farah Ahmed, Malak Mohamed, Reem Khaled, Omar Nasser, and Yousra hatem   
**Supervisor:** Eng. Mary Milad  

---

## Project Overview

Accurate measurement of fetal **Head Circumference (HC)** from 2D standard-plane obstetric ultrasound images is essential for estimating gestational age, monitoring fetal growth, and screening for abnormalities such as intrauterine growth restriction (IUGR), microcephaly, and macrocephaly. Manual caliper tracing suffers from inter- and intra-observer variability caused by acoustic speckle noise, low soft-tissue contrast, and cranial shadowing.

### Research Question
> Does **edge-preserving speckle-reduction preprocessing** experimentally improve automated fetal head segmentation overlap and physical HC measurement accuracy (in mm) compared with raw/normalized ultrasound images?

### Reference Baselines
| Reference | Method | Dice (DSC %) | Mean Absolute HC Error (mm) |
|---|---|---:|---:|
| van den Heuvel et al. (2018) | Haar-like features + Random Forest + Hough transform + Ellipse fitting | 97.00% | 2.80 mm |
| Sobhaninia et al. (2019) | Multi-task Link-Net CNN + Ellipse parameter estimation | 96.84% | 2.12 mm |

---

## Dataset

**HC18 Grand Challenge Dataset** — [Zenodo Record 1322001](https://zenodo.org/records/1322001)
- **999 labeled training images** (`*_HC.png`, predominantly 800×540 px grayscale; 48 images have varying dimensions) + **999 expert hollow ellipse contour annotations** (`*_Annotation.png`).
- **335 unannotated official test images** (`test_set/`).
- Metadata CSVs:
  - `training_set_pixel_size_and_HC.csv` (`filename`, `pixel size`, `head circumference (mm)`)
  - `test_set_pixel_size.csv` (`filename`, `pixel size`)
- **Phase 1 EDA highlights:**
  - 0 missing values across all 999 CSV rows; 100% filename match.
  - 3 exact duplicate file groups identified for deduplication prior to splitting.
  - HC range: **44.30 – 346.40 mm** (mean 174.38 mm, median 174.06 mm, SD 65.28 mm); IQR-flagged extremes correspond to valid 1st and 3rd trimester scans and are retained.
  - Pixel size range: **0.0494 – 0.3933 mm/px** (mean 0.1398 mm/px, SD 0.0530 mm/px).

> Raw dataset images and archives under `data/raw/` are gitignored due to size. Download the dataset from Zenodo and place extracted folders and CSVs in `data/raw/`.

---

## Repository Structure

```text
Obstetric-Ultrasound-Segmentation-and-Measurement/
├── data/
│   ├── raw/                  # Raw HC18 images, CSVs, and archives/ (gitignored)
│   ├── interim/              # Deduplicated metadata and flood-filled solid binary masks (gitignored)
│   ├── processed/            # Resized, normalized, and despeckled images/masks (gitignored)
│   └── splits/               # Leakage-free exam-grouped stratified train/val/test CSV manifests
├── notebooks/
│   ├── 01_phase1_eda.ipynb                   # Archival Phase 1 Exploratory Data Analysis
│   ├── 02_preprocessing_and_splitting.ipynb  # Deduplication, mask fill, despeckling, grouped split
│   ├── 03_baseline_training.ipynb            # Baseline segmentation model training & loss tuning
│   └── 04_evaluation_and_comparison.ipynb    # Pixel & biometric evaluation vs. literature baselines
├── src/
│   ├── config.py             # Centralized paths, column names, image dimensions, random seed
│   ├── data_prep/            # Duplicate cleaning, contour flood-fill, exam-grouped stratified split
│   ├── preprocessing/        # Dimension standardization (+ mm/px scaling), normalization, despeckling
│   ├── models/               # Baseline U-Net, ResNet-34 U-Net (ImageNet encoder), losses, trainer,
│   │                         #   run_phase3_training.py (CLI for all Phase 3 runs)
│   ├── postprocessing/       # Contour extraction, cv2.fitEllipse, Ramanujan HC (mm),
│   │                         #   validation-only threshold calibration (threshold_calibration.py)
│   ├── evaluation/           # Confusion matrix, Sensitivity, Specificity, F1/DSC, AUC-ROC, HD, AD, MD,
│   │                         #   per-image & band specificity, bootstrap CIs, Bland-Altman, Wilcoxon
│   ├── explainability/       # Phase 3: Seg-Grad-CAM and occlusion sensitivity on HC
│   └── clinical/             # OPTIONAL Verburg et al. (2008) clinician GUI — optional in the brief, not built
├── checkpoints/              # Phase 2 baselines (baseline_unet_*.pt, extra seeds p2_baseline_*_s43/44.pt)
│                             #   and Phase 3 models (p3_e1_resnet34_pre_s42/43/44.pt = final ensemble, p3_e2_*, p3_e3_*)
├── reports/
│   ├── figures/              # Generated plots, overlays, and confusion matrices
│   ├── phase1_report.pdf     # Phase 1 written report
│   ├── phase1_presentation.pdf / .pptx
│   ├── hc18_csv_schema_summary.csv
│   ├── hc18_image_dimensions.csv
│   ├── phase2_report.md      # Phase 2 report (data prep, baseline model, evaluation, statistics)
│   ├── phase3_report.md      # Phase 3 report (improved model, final test, explainability, error analysis)
│   ├── phase3_*.csv          # Phase 3 training runs, validation selection, test summaries, statistics
│   ├── test_*.csv            # Test-set metrics, per-image predictions, statistical summary, paired tests
│   └── val_threshold_*.csv   # Validation-only threshold calibration results
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Reproducing the Results

Run from the repository root (each step reads the outputs of the previous one):

```bash
python src/data_prep/run_data_prep.py                 # dedup, solid masks, exam-grouped split
python src/preprocessing/run_preprocessing.py         # resize + mm/px recalibration, normalization, despeckling
python src/models/run_training.py                     # train baseline U-Net (raw_norm and despeckled arms)
python src/postprocessing/run_postprocessing.py       # ellipse fitting + HC (mm) + biometric metrics (test)
python src/evaluation/run_evaluation.py               # pixel metrics, ROC, literature comparison
python src/evaluation/run_statistics.py               # bootstrap CIs, Bland-Altman, Wilcoxon (CPU, CSVs only)
python src/postprocessing/threshold_calibration.py --arm raw_norm   # VALIDATION-only threshold sweep
```

Phase 3 (full command list in `reports/phase3_report.md`, Section 8):

```bash
python src/models/run_phase3_training.py --arch resnet34_unet --pretrained --height 256 --width 384 \
    --epochs 15 --lr 5e-4 --batch-size 8 --pos-weight 1.0 --amp --seed 42 --run-name p3_e1_resnet34_pre_s42
python src/evaluation/run_phase3_evaluation.py select --models phase3_ensemble=p3_e1_resnet34_pre_s42.pt,p3_e1_resnet34_pre_s43.pt,p3_e1_resnet34_pre_s44.pt
python src/evaluation/run_phase3_evaluation.py test --models phase3_final=p3_e1_resnet34_pre_s42.pt,p3_e1_resnet34_pre_s43.pt,p3_e1_resnet34_pre_s44.pt --fixed-threshold phase3_final:0.55
python src/explainability/run_explainability.py --checkpoint p3_e1_resnet34_pre_s42.pt --label phase3_s42 --threshold 0.60
python src/evaluation/run_error_analysis.py --label phase3_final --checkpoints p3_e1_resnet34_pre_s42.pt p3_e1_resnet34_pre_s43.pt p3_e1_resnet34_pre_s44.pt --threshold 0.55
```

The pretrained ResNet-34 weights are downloaded automatically by PyTorch the first time (`~/.cache/torch/hub/checkpoints/resnet34-*.pth`).

The notebooks in `notebooks/` run the same steps with explanations and figures.
The test split is used only for final evaluation; thresholds, filters and models are selected on the validation split.

---

## Project Roadmap

1. **Phase 1 (Completed):** Problem formulation, literature review, and HC18 EDA (`notebooks/01_phase1_eda.ipynb`, `reports/phase1_report.pdf`).
2. **Phase 2 (Completed):** Deduplication (999 → 994), solid mask generation (incl. 4 border-clipped repairs), 256×384 standardization with mm/px recalibration, robust normalization, Perona-Malik despeckling arm, leakage-free exam-grouped HC-stratified 70/15/15 split, baseline U-Net with Dice + weighted BCE, ellipse fitting + Ramanujan HC, pixel and biometric evaluation vs. van den Heuvel et al. (2018) and Sobhaninia et al. (2019), with bootstrap CIs and paired significance tests (`reports/phase2_report.md`).
   - Internal test (n = 153), raw-normalized arm: DSC 97.16%, mean HC error 2.83 mm (95% CI 2.44–3.26), bias +1.65 mm.
   - Despeckling (Perona-Malik): worse for the seed-42 models (p = 0.0016), but the Phase 3 seed study showed no consistent difference across seeds; raw_norm is kept as the simpler input.
3. **Phase 3 (Completed, `reports/phase3_report.md`):** ImageNet-pretrained ResNet-34 U-Net at 256×384 (transfer learning), pos_weight 1.0, validation-calibrated threshold, 3-seed ensemble; all choices made on validation, test used once.
   - Internal test (n = 153): DSC 97.52%, HD 1.40 mm, mean HC error **2.08 mm** (95% CI 1.72–2.53; baseline 2.83), bias **+0.12 mm** (baseline +1.65), AD > 5 mm in 8 images (baseline 22); paired Wilcoxon p < 0.001.
   - Explainability: Seg-Grad-CAM (mask and boundary targets) and occlusion sensitivity on HC. Error analysis of 13 failures in 3 groups with clinical implications.
   - **Optional, not built:** clinician GUI with Verburg et al. (2008) percentile charts (`src/clinical/`), higher-EPI despeckling.
