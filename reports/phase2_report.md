# Phase 2 Report — Data Preparation, Preprocessing, and Baseline Model Development

**Course:** SBES426 — Medical Pattern Recognition (Cairo University, Faculty of Engineering, Fall 2026)  
**Team:** Team 2 — Farah Ahmed, Malak Mohamed, Reem Khaled, Omar Nasser, and Yousra Hatem  
**Supervisor:** Eng. Mary Milad  
**Project:** Obstetric Ultrasound Segmentation and Fetal Head Circumference (HC) Measurement  

---

## 1. Data Cleaning & Preprocessing Pipeline

Building on the Phase 1 Exploratory Data Analysis of the **HC18 Grand Challenge** dataset (999 labeled ultrasound scans, 999 expert hollow ellipse annotations, and 335 unannotated test images), we implemented a reproducible modular data preparation and preprocessing pipeline in `src/data_prep/` and `src/preprocessing/` (executed via `notebooks/02_preprocessing_and_splitting.ipynb`).

### 1.1 Duplicate Detection & Resolution
All 999 ultrasound images (`*_HC.png`) and 999 annotations (`*_Annotation.png`) were audited using **two-level SHA-256 hashing** (raw file bytes and decoded grayscale pixel arrays) with Union-Find clustering. Beyond the **3 exact file-hash duplicate groups** flagged in Phase 1, decoded-pixel hashing uncovered a **4th pixel-identical annotation duplicate** (`306_2HC.png` and `308_HC.png`, whose PNG headers differed while the annotation arrays were 100% identical and the ultrasound mean absolute difference was `0.0439 / 255`). Within each group, one canonical primary scan was retained and redundant copies were removed prior to splitting (`999 -> 994` unique cleaned images):

| Group | Match Type | Kept Scan | Dropped Redundant Scan(s) | Pixel Size (mm/px) | HC (mm) | Ultrasound MAD vs. Kept |
|---:|---|---|---|---:|---:|---:|
| 1 | Exact pixel annotation | `308_HC.png` | `306_2HC.png` | 0.175531 | 165.68 | 0.0439 |
| 2 | Exact file annotation | `484_HC.png` | `482_2HC.png`, `483_3HC.png` | 0.145447 | 174.99 | 0.7133 (`482`/`483` exact 0.0) |
| 3 | Exact file annotation | `630_HC.png` | `629_2HC.png` | 0.130545 | 166.73 | 0.1692 |
| 4 | Exact file annotation | `978_3HC.png` | `979_4HC.png` | 0.261567 | 312.49 | 0.0935 |

All valid 1st- and 3rd-trimester HC extremes flagged by IQR in Phase 1 (range `44.30 – 346.40 mm`) were intentionally preserved because they represent genuine gestational stages rather than measurement errors.

### 1.2 Hollow Ellipse Contour to Solid Binary Mask Conversion
Expert HC18 annotations are stored as 1-pixel hollow white ellipses on black backgrounds. We converted all 994 cleaned annotations into solid binary segmentation masks (`0` = background, `1` = fetal head):
- **990 masks** were filled directly via `scipy.ndimage.binary_fill_holes`.
- **4 border-clipped annotations** (`231_HC`, `427_2HC`, `776_HC`, `977_HC`) intersected the top or bottom image boundary, forming open C-arcs that remain hollow under standard flood-fill. Our pipeline automatically detected these (`filled_px <= 2 * contour_px`) and repaired them by fitting the exact ellipse (`cv2.fitEllipse`) to the white contour coordinates and rasterizing the filled interior clipped cleanly at the image boundary (`reports/figures/data_prep_mask_verification.png`).

### 1.3 Spatial Standardization & Anisotropic Pixel-Size Recalibration
- Because 24 labeled pairs deviate from the majority `800 × 540` resolution, all 994 images (`cv2.INTER_AREA`) and solid masks (`cv2.INTER_NEAREST`) were standardized to **`256 × 384`** (aspect ratio `1.5`, matching native `800 / 540 = 1.4815`).
- Exact per-axis physical spacings were recalibrated as:
  \[
  p_x' = p_{\text{orig}} \cdot \frac{W_{\text{orig}}}{W_{\text{target}}}, \qquad
  p_y' = p_{\text{orig}} \cdot \frac{H_{\text{orig}}}{H_{\text{target}}}
  \]
- **Calibration Validation (all 994 resized masks):** Fitting ellipses to the resized `256 × 384` masks in recalibrated millimeter space recovered CSV ground-truth HC with **MAE = `0.285 mm`**, **Median |Err| = `0.261 mm`**, and **95th percentile = `0.515 mm`** (`reports/figures/preprocessing_calibration_check.png`).

### 1.4 Intensity Normalization & Edge-Preserving Speckle Reduction
- **Normalization:** Applied `robust_minmax` normalization (`[0.5, 99.5]` percentile scaling computed over non-zero active ultrasound sector pixels while preserving pure-black padding borders at `0`).
- **Edge-Preserving Despeckling Benchmark:** To investigate our research question experimentally without touching the test split, we implemented and benchmarked **Bilateral**, **Perona-Malik Anisotropic Diffusion** (`n_iter=12, kappa=18.0, gamma=0.15`), and **Non-Local Means (NLM)** exclusively on the **Validation split (`n = 148`)**:

| Filter | ENL (↑ smoother) | CNR (↑ contrast) | EPI (↑ edge fidelity) | Interior Speckle Var Reduction | Runtime (ms/img) |
|---|---:|---:|---:|---:|---:|
| `raw_normalized` *(Control Arm)* | 1.897 | 0.5679 | 1.0000 | 0.00% | 0.00 |
| `bilateral` | 2.054 | 0.5667 | 0.8302 | 7.08% | 5.40 |
| `anisotropic_diffusion` *(Experimental Arm)* | **2.085** | 0.5645 | 0.6699 | **7.49%** | 20.65 |
| `nlm` | 1.982 | **0.5722** | **0.9168** | 5.01% | 176.26 |

Two parallel processed datasets (`images_raw_norm/` and `images_despeckled/` using Perona-Malik Anisotropic Diffusion) were exported so our baseline model could be trained identically on both arms (`reports/figures/preprocessing_filter_comparison.png`).

---

## 2. Leakage-Free Data Splitting Strategy

- **Multi-Plane Exam Grouping:** Auditing the filenames revealed that consecutive multi-plane scans from the same exam appear as runs of `*_2HC.png`, `*_3HC.png`, `*_4HC.png`, `*_7HC.png` immediately preceding their primary `*_HC.png` scan. Reconstructing **`779` unique exam groups** (`exam_group_id`, within-group median HC spread = `4.55 mm`) ensured that sibling ultrasound planes from the same examination never leaked across Train, Validation, and Test.
- **HC-Stratified Splitting (`70% / 15% / 15%`, `RANDOM_SEED = 42`):** Exams were stratified across 6 clinical HC size strata (`<100`, `100–150`, `150–200`, `200–250`, `250–300`, `>300` mm). Automated assertions verified **zero overlap** across all splits by `exam_group_id`, `filename`, `us_pixel_sha256`, and `ann_pixel_sha256` (`reports/figures/data_prep_split_distribution.png`).

| Split | Images | Share (%) | Unique Exams | Mean HC (mm) | Median HC (mm) | SD HC (mm) | Mean Pixel Size (mm/px) | FG Pixels (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 693 | 69.72% | 545 | 173.93 | 174.10 | 64.89 | 0.13911 | 30.59% |
| Validation | 148 | 14.89% | 117 | 173.40 | 173.09 | 61.46 | 0.13813 | 30.52% |
| Internal Test | 153 | 15.39% | 117 | 176.59 | 173.96 | 70.90 | 0.14379 | 29.44% |
| **Total** | **994** | **100.00%** | **779** | **174.26** | **174.06** | **65.34** | **0.13968** | **30.41%** |

---

## 3. Imbalance Handling

1. **Pixel-Level Class Imbalance (`30.59%` Foreground vs. `69.41%` Background on Train):**
   - Trained with a combined **Soft Dice Loss + Class-Weighted BCEWithLogitsLoss** (`0.5 * SoftDice + 0.5 * WeightedBCE`), using positive class weight `pos_weight = 2.269` computed strictly from the training masks.
2. **Trimester / Size Distribution Imbalance (`54%` of scans lie in `150–200 mm`):**
   - Combined exam-level HC-bin stratification with tempered inverse-frequency stratum sampling (`WeightedRandomSampler`, `power = 0.5`) and synchronized **training-only augmentations**: horizontal flip (`p = 0.5`), vertical flip (`p = 0.2`), affine rotation (`±15°`), mild scale (`±8%`), translation (`±5%`), brightness/contrast jitter (`±15%`), and subtle Gaussian sensor noise (`σ = 0.02`).

---

## 4. Baseline Model Architecture, Training Settings & Postprocessing

### 4.1 Architecture (`src/models/unet.py`)
- **Model:** Lightweight 4-stage 2D **Baseline U-Net** (`491,729` trainable parameters).
- **Channel Progression:** Encoder `1 -> 8 -> 16 -> 32 -> 64`, Bottleneck `128` (with `Dropout2d(0.15)`), Decoder `64 -> 32 -> 16 -> 8 -> 1` using double `3×3 Conv -> BatchNorm2d -> ReLU` blocks, `2×2 MaxPool2d`, bilinear upsampling, and skip connections.

### 4.2 Training Settings (`src/models/trainer.py`, `notebooks/03_baseline_training.ipynb`)
- **Input Resolution:** `128 × 192` grayscale `[0, 1]` (preserving HC18 aspect ratio).
- **Optimizer & Schedule:** `AdamW` (`lr = 2e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`eta_min = 1e-5`), gradient norm clipping (`max_norm = 2.0`).
- **Batch Size / Epochs / Seed:** `batch_size = 16`, `epochs = 18`, `early_stopping_patience = 7`, `RANDOM_SEED = 42`, CPU training (~6.2 min per arm).
- **Validation Convergence:** Both arms reached their best validation Dice at Epoch 14 without overfitting (`reports/figures/baseline_training_curves.png`, `reports/baseline_training_summary.csv`):
  - **Raw Normalized (`raw_norm`):** Best Val Dice = **`97.00%`**, Val IoU = **`94.27%`**, Val Loss = `0.05698`.
  - **Despeckled (`despeckled`):** Best Val Dice = **`97.01%`**, Val IoU = **`94.28%`**, Val Loss = `0.05628`.
  - Validation Dice stays above training Dice throughout because training images are augmented, dropout is active and the stratum sampler over-draws the hardest (smallest and largest) heads. Early stopping never triggered and training loss was still decreasing at epoch 18, so the model is limited by capacity, resolution and training time rather than by overfitting.
  - *Reproducibility note:* each arm was trained once (seed 42). Re-training on a different machine produced noticeably different test results for the same configuration, so Phase 3 reports results over several seeds.

### 4.3 Postprocessing & Physical HC Measurement (`src/postprocessing/ellipse_fitting.py`)
1. Bilinearly upsample predicted soft probability maps from `128 × 192` back to each scan's **native original resolution** (`~800 × 540`) for exact evaluation against full-resolution expert masks using native `pixel size (mm/px)`.
2. Threshold at `0.5`, apply morphological closing (`7×7` elliptical kernel), fill internal holes (`binary_fill_holes`), and keep the largest connected component.
3. Extract the external boundary contour (`cv2.findContours`), fit a least-squares ellipse (`cv2.fitEllipse`) in physical millimeter coordinates to obtain semi-axes \((a, b)\), and compute physical Head Circumference via **Ramanujan's second approximation**:
   \[
   h = \frac{(a - b)^2}{(a + b)^2}, \qquad
   \mathrm{HC} = \pi (a + b)\left(1 + \frac{3h}{10 + \sqrt{4 - 3h}}\right)
   \]

---

## 5. Evaluation Results & Comparison with Reference Baselines

All metrics below were computed on the strictly held-out **Internal Test Split (`n = 153` unseen images across `117` unseen exams; `66,083,122` native pixels)** via `notebooks/04_evaluation_and_comparison.ipynb`, using the checkpoints in `checkpoints/` (`baseline_unet_raw_norm.pt`, `baseline_unet_despeckled.pt`). All test CSVs and figures in `reports/` were regenerated from these exact checkpoints so that every number in this report matches the saved models.

### 5.1 Pixel-Level Classification Metrics (Internal Test Set, `n = 153`)

Pooled over all test pixels (the confusion matrix requested in the project brief):

| Input Arm | TN (px) | FP (px) | FN (px) | TP (px) | Sensitivity (%) | Specificity (%) | Precision (%) | F1 / Pixel DSC (%) | Accuracy (%) | AUC-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw Normalized (`raw_norm`)** | 46,019,737 | 604,978 | 456,832 | 19,001,575 | 97.65% | **98.70%** | **96.91%** | **97.28%** | **98.39%** | **0.99897** |
| **Despeckled (`despeckled`)** | 45,958,293 | 666,422 | 432,893 | 19,025,514 | **97.78%** | 98.57% | 96.62% | 97.19% | 98.34% | 0.99895 |

Because pooled metrics are dominated by large heads and by easy background far from the skull, we also report **per-image** metrics (mean ± SD over the 153 images, every head weighted equally) and a **band specificity** computed only on background pixels inside the head bounding box enlarged by 20% on each side (the hard negatives next to the skull):

| Input Arm | Sensitivity per image (%) | Specificity per image (%) | Dice per image (%) | Band Specificity, pooled (%) | Band Specificity per image (%) |
|---|---:|---:|---:|---:|---:|
| `raw_norm` | 97.38 ± 2.97 | 98.65 ± 1.04 | 96.82 ± 2.73 | 97.66 | 97.26 ± 3.25 |
| `despeckled` | 97.25 ± 6.40 | 98.51 ± 1.15 | 96.48 ± 5.45 | 97.42 | 97.04 ± 3.53 |

- Band specificity is about 1 point lower than pooled specificity, confirming that the pooled value is inflated by trivially easy background. AUC-ROC (≈ 0.999 for both arms) is at its ceiling and cannot separate the two models.
- Confusion matrices: `reports/figures/confusion_matrix.png`; ROC curves: `reports/figures/roc_curves.png`; per-image values: `reports/test_pixel_metrics_per_image_{arm}.csv`.

### 5.2 Biometric Metrics & Literature Comparison

| Method | Pipeline | Eval Split | DSC (%) | HD (mm) | HD95 (mm) | Mean AD (mm) [95% CI] | Median AD (mm) | Mean MD (mm) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| van den Heuvel et al. (2018) | Haar + Random Forest + Hough + Ellipse fit | Official HC18 Test (`n=335`) | 97.00% | — | — | 2.80 | — | — |
| Sobhaninia et al. (2019) | Multi-task Link-Net CNN + Ellipse Tuner | Official HC18 Test (`n=335`) | 96.84% | — | — | **2.12** | — | — |
| **Our Baseline U-Net (`raw_norm`)** | 4-stage U-Net (492k) + `cv2.fitEllipse` | Internal Test (`n=153`) | **97.16% ± 2.40%** | **1.70 ± 1.12** | **1.56** | **2.83 ± 2.65** [2.44, 3.26] | **2.24** | **+1.65 ± 3.51** |
| **Our Baseline U-Net (`despeckled`)** | Perona-Malik + 4-stage U-Net + `cv2.fitEllipse` | Internal Test (`n=153`) | 96.70% ± 6.41% | 1.72 ± 1.46 | 1.59 | 3.27 ± 3.88 [2.69, 3.93] | 2.38 | +2.19 ± 4.58 |

*95% CIs are percentile bootstrap intervals (5,000 resamples of the 153 test images, seed 42; `src/evaluation/run_statistics.py`, `reports/test_statistical_summary.csv`).*

**How to read the literature comparison.** The official HC18 test labels are not public, so our numbers come from our own exam-disjoint internal test split and are *indicative*, not a head-to-head comparison. Within that caveat: the `raw_norm` baseline's DSC (97.16%) is in line with both papers; its mean AD confidence interval (2.44–3.26 mm) **contains** van den Heuvel et al.'s 2.80 mm and lies **above** Sobhaninia et al.'s 2.12 mm. The defensible statement is therefore that the baseline is **comparable to van den Heuvel et al. (2018) and not yet as accurate as Sobhaninia et al. (2019)** in HC error.

#### Trimester-Stratified Biometric Performance (`n = 153`)

| Model | Trimester Stage | Images | DSC (%) | HD (mm) | Mean AD (mm) | Mean MD (mm) | Mean relative error (%) | van den Heuvel (2018) AD (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BaselineUNet (raw_norm)` | 1st Trimester (`<100 mm`) | 30 | **94.46%** | **1.57** | **2.70** | +1.27 | **3.95** | 3.10 |
| `BaselineUNet (raw_norm)` | 2nd Trimester (`100–250 mm`) | 96 | **97.93%** | **1.37** | **2.27** | +1.56 | **1.29** | 2.40 |
| `BaselineUNet (raw_norm)` | 3rd Trimester (`>250 mm`) | 27 | 97.41% | 3.00 | **4.99** | +2.39 | **1.67** | 4.80 |
| `BaselineUNet (despeckled)` | 1st Trimester (`<100 mm`) | 30 | 92.44% | 1.86 | 3.54 | +0.35 | 5.34 | 3.10 |
| `BaselineUNet (despeckled)` | 2nd Trimester (`100–250 mm`) | 96 | 97.82% | 1.44 | 2.49 | +1.93 | 1.41 | 2.40 |
| `BaselineUNet (despeckled)` | 3rd Trimester (`>250 mm`) | 27 | **97.44%** | **2.56** | 5.76 | +5.14 | 1.91 | 4.80 |

Relative error (AD as % of true HC, `reports/test_relative_error_by_trimester.csv`) shows that the **1st trimester is the hardest stage relative to head size** (≈ 4% vs ≈ 1.3–1.7%), even though the 3rd trimester has the largest error in millimetres.

- Literature & trimester comparison chart: `reports/figures/literature_comparison.png`
- Qualitative ellipse overlays & Bland-Altman plots: `reports/figures/postprocessing_ellipse_overlays.png`, `reports/figures/biometric_bland_altman_and_scatter.png`

### 5.3 Statistical Analysis

**Bland-Altman agreement (`raw_norm`).** Bias = **+1.65 mm** (95% CI 1.11–2.21 mm); 95% limits of agreement **−5.24 mm to +8.54 mm**, i.e. for 95% of scans the predicted HC lies between 5.2 mm below and 8.5 mm above the expert value. Regressing the difference on the mean HC gives a slope of **+0.85 mm per 100 mm of HC (p = 0.034)**: a small but statistically significant proportional bias, so the overestimation grows with head size. For `despeckled` the bias is +2.19 mm, the limits are −6.80 to +11.17 mm, and the proportional bias is stronger (+2.5 mm per 100 mm, p < 0.001).

**Paired comparison of the two arms** (two-sided Wilcoxon signed-rank test on per-image values, same 153 images; `reports/test_paired_wilcoxon.csv`):

| Metric | `raw_norm` mean | `despeckled` mean | Images where `raw_norm` is better | p-value | p-value without `10_2HC.png` |
|---|---:|---:|---:|---:|---:|
| AD (mm) | 2.83 | 3.27 | 91 / 153 | **0.0016** | **0.0023** |
| Ellipse DSC (%) | 97.16 | 96.70 | 90 / 153 | **0.028** | **0.038** |
| HD (mm) | 1.70 | 1.72 | 75 / 153 | 0.44 | 0.53 |

**Failure counts (`raw_norm` / `despeckled`):** AD > 5 mm in 22 / 30 images; relative error > 3% in 20 / 26 images; ellipse DSC < 90% in 5 / 4 images.

### 5.4 Key Findings & Error Analysis
1. **Least-squares ellipse fitting improves segmentation overlap on both arms:** Converting cleaned U-Net masks to fitted ellipses improved mean DSC from `96.83% -> 97.16%` (`+0.33%`) on `raw_norm` and `96.38% -> 96.70%` (`+0.32%`) on `despeckled`, confirming that geometric fitting bridges shadowed skull arcs.
2. **Experimental answer to our speckle-reduction hypothesis — negative, and systematic:** Perona-Malik Anisotropic Diffusion (`EPI = 0.6699`) slightly increased global pixel sensitivity (`97.78% vs. 97.65%`) and helped some noisy 3rd-trimester scans (e.g., `896_HC.png`: `0.32 mm vs. 6.11 mm`; `859_HC.png`: `0.02 mm vs. 5.58 mm`). However, it erased the thin skull wall of the faint 1st-trimester scan `10_2HC.png` (`GT HC = 62.31 mm`; despeckled DSC `23.1%`, AD `28.65 mm` vs. raw DSC `83.1%`, AD `3.35 mm`). This is **not** a single-image effect: across all 153 paired images, `raw_norm` has lower HC error (Wilcoxon p = 0.0016), and the difference remains significant after removing `10_2HC.png` (p = 0.0023). Despeckling also increased the overestimation bias (MD `+2.19` vs `+1.65 mm`) and the proportional bias on large heads. We therefore reject Perona-Malik despeckling as a preprocessing step for this task.

   > **Update after Phase 3 (seed study):** this comparison uses one trained model per arm (seed 42). Retraining both arms with seeds 43 and 44 showed that the direction of the difference changes with the seed (seed 43: p = 0.998, no difference; seed 44: despeckled better, p = 0.015; mean AD over 3 seeds 2.99 vs 3.09 mm). The correct conclusion is therefore *no consistent benefit* from Perona-Malik despeckling, not a systematic harm. See `reports/phase3_report.md`, Section 4.4.
3. **Positive overestimation bias, growing with head size:** Both models over-estimate HC (`MD = +1.65 mm` on `raw_norm`, `+2.19 mm` on `despeckled`), most strongly on large 3rd-trimester skulls (`999_HC.png`: `GT = 330.7 mm`, `Pred = 346.7 mm`, `+16.0 mm`; `962_HC.png`: `+15.0 mm`). Likely causes are `pos_weight = 2.269` (which shifts the 0.5 probability contour outward on a task whose 30/70 imbalance is only mild) and the coarse `128 × 192` network input, where one pixel spans about 1.1–1.5 mm on large heads and a 1 mm outward boundary shift adds about 2π ≈ 6.3 mm to HC.
4. **Measurement chain is not the bottleneck:** Applied to the ground-truth masks, the same contour → ellipse → Ramanujan chain recovers the CSV HC within `0.285 mm` on average (Section 1.3), so the remaining error comes from the predicted boundary, not from the geometry.

### 5.5 Validation-Only Threshold Calibration (prepared for Phase 3)

To test the explanation in finding 3 without touching the test set, we swept the probability threshold from 0.30 to 0.70 on the **validation split only** (`src/postprocessing/threshold_calibration.py`; `reports/val_threshold_sweep_{arm}.csv`; `reports/figures/val_threshold_calibration_{arm}.png`):

| Arm | Validation AD at 0.5 (mm) | Validation MD at 0.5 (mm) | Selected threshold | Validation AD (mm) | Validation MD (mm) |
|---|---:|---:|---:|---:|---:|
| `raw_norm` | 2.77 | +2.05 | **0.65** | **2.20** | +0.41 |
| `despeckled` | 3.16 | +2.70 | **0.70** | **2.15** | +0.38 |

Raising the threshold removes most of the bias and lowers validation AD by about 0.6–1.0 mm, which supports the outward-shift explanation. Dropping contour points on the image border before ellipse fitting (`exclude_border_points=True`) made no difference on the validation split, so it is kept off. **The calibrated thresholds have not been applied to the test set**; they become part of the Phase 3 pipeline and are evaluated on the test set only once, with the final Phase 3 model.

---

## 6. Limitations & Planned Improvements for Phase 3

### Current Limitations
- **Coarse baseline input resolution (`128 × 192`) and small capacity (`491k` parameters):** Fine skull-wall localization on large 3rd-trimester scans (where `1 px` at `128 × 192` spans `~0.8–1.5 mm`) limits sub-millimeter boundary accuracy; training loss was still decreasing when training stopped.
- **Over-smoothing trade-off of Perona-Malik diffusion:** Lower edge preservation (`EPI = 0.6699`) harmed low-contrast 1st-trimester fetal heads and increased HC error systematically (Section 5.3).
- **Positive HC bias (`+1.65 mm`) with proportional component:** Training with `pos_weight = 2.269` shifts the `0.5` probability contour outward; validation threshold calibration (Section 5.5) or boundary-aware losses can bring `MD` closer to `0.0 mm`.
- **Single training run per arm:** Results depend on the random seed and hardware; re-training changed test results noticeably. Phase 3 reports mean ± SD over several seeds.
- **Internal test set only:** Comparisons with the literature use a different test set; bootstrap CIs quantify the uncertainty of our own estimate but not the dataset difference.
- **Single-stage segmentation only:** Unlike Sobhaninia et al. (2019), the baseline does not yet incorporate direct ellipse/boundary regression or multi-task supervision.

### Phase 3 Action Plan
1. **Model improvement (mandatory):** Transfer learning with an ImageNet-pretrained encoder U-Net, trained at the full standardized `256 × 384` resolution (GPU), with a reduced `pos_weight` and validation-calibrated probability threshold, compared against this baseline over several seeds.
2. **Same-metric test evaluation (mandatory):** Pixel metrics (pooled, per-image and band specificity), biometric metrics, trimester breakdown, Bland-Altman, bootstrap CIs and paired Wilcoxon tests against this baseline and the reference papers.
3. **Explainability (mandatory):** Seg-Grad-CAM for the U-Net (optionally occlusion sensitivity on predicted HC).
4. **Failure analysis (mandatory):** Cases with AD > 5 mm, relative error > 3% or DSC < 90%, grouped by cause, with clinical implications.
5. **Optional, after the above:** Higher-EPI despeckling (NLM) or two-channel `[raw, despeckled]` input; clinician GUI with Verburg et al. (2008) growth charts (`src/clinical/`).
