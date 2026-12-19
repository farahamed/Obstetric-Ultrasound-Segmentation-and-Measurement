# Phase 3 Report — Model Improvement, Final Evaluation, Explainability and Error Analysis

**Project:** Obstetric Ultrasound Segmentation and Fetal Head Circumference (HC) Measurement (HC18)
**Course:** SBES426 Medical Pattern Recognition — Team 2
**Notebook:** `notebooks/06_phase3_improvement_explainability_error_analysis.ipynb`

---

## 0. Summary

| | Phase 2 baseline (as reported) | **Phase 3 final model** |
|---|---|---|
| Model | U-Net, 491 k params, 128×192, threshold 0.5 | ResNet-34 U-Net, ImageNet-pretrained encoder, 24.4 M params, 256×384, 3-seed ensemble, threshold 0.55 chosen on validation |
| Ellipse DSC (%) | 97.16 (CI 96.74–97.51) | **97.52** (CI 96.72–98.00) |
| Hausdorff distance (mm) | 1.70 ± 1.12 | **1.40 ± 1.11** |
| Mean absolute HC error, AD (mm) | 2.83 ± 2.65 (CI 2.44–3.26) | **2.08 ± 2.59** (CI 1.72–2.53) |
| Median AD (mm) | 2.24 | **1.51** |
| Mean signed error, MD (mm) | **+1.65** (CI +1.11 to +2.22) | **+0.12** (CI −0.41 to +0.61) |
| Images with AD > 5 mm | 22 / 153 | **8 / 153** |
| Images with relative error > 3 % | 20 / 153 | **8 / 153** |

* All model and threshold choices were made on the **validation** split. The test split was used once, at the end.
* Compared with the Phase 2 baseline, the final model reduces HC error significantly (paired Wilcoxon p = 8.6 × 10⁻⁸). It also beats the baseline when the baseline gets its own validation-calibrated threshold (2.44 → 2.08 mm, p = 7.0 × 10⁻⁵).
* The overestimation bias of Phase 2 (+1.65 mm) is removed (+0.12 mm; the 95 % CI contains 0).
* Results are repeated over **three training seeds** (42, 43, 44), for the final model and for both Phase 2 arms.
* An important correction to Phase 2: with more seeds, **despeckling is not consistently worse**. The Phase 2 p = 0.0016 was a property of the seed-42 pair of models (Section 4.4).

---

## 1. Requirement checklist (doctor's Phase 3 brief)

| Requirement | Where |
|---|---|
| Improve the baseline (transfer learning, tuning, architecture, ensembles) | Sections 2–3: pretrained ResNet-34 encoder, 256×384, pos_weight 1.0, validation threshold, 3-seed ensemble |
| Final evaluation on the held-out test set with the Phase 2 metrics, vs. baseline and reference paper | Section 4 |
| At least one explainability method | Section 5: Seg-Grad-CAM (2 targets) + occlusion sensitivity on HC |
| Examine misclassified cases, causes and clinical implications | Section 6 |
| Report / clean reproducible repo / presentation | This report, `README.md` (commands), notebook 06; the presentation is prepared separately |

---

## 2. What was changed and why

### 2.1 Problems found in the Phase 2 baseline
1. **Low input resolution (128×192):** one network pixel covers about 0.8–1.5 mm on large heads, so the skull edge cannot be placed precisely. The 3rd trimester had the largest errors (AD 4.99 mm).
2. **Small capacity, trained from scratch (491 k parameters):** training loss was still falling at the last epoch.
3. **Outward bias (+1.65 mm):** `pos_weight = 2.269` in the BCE loss rewards predicting "head" at uncertain pixels. This pushes the 0.5 contour outward, so the fitted ellipse gets bigger.

### 2.2 Changes (each one targets one problem)
| Change | Targets | Implementation |
|---|---|---|
| **Transfer learning:** ResNet-34 encoder with ImageNet weights | 2 | `src/models/resnet_unet.py`. The RGB filters of the first convolution are summed into one grey-scale filter and the classifier is dropped. Weights: official torchvision/timm ResNet-34 release. |
| **Full resolution 256×384** | 1 | same preprocessing as Phase 2, just no further downsizing |
| **pos_weight = 1.0** | 3 | `--pos-weight 1.0` (`TrainConfig.pos_weight_override`) |
| **Validation-calibrated threshold** | 3 | `src/postprocessing/threshold_calibration.py` (from the Phase 2 fixes), for every candidate |
| **3-seed ensemble** (average of the probability maps) | variance | `src/evaluation/run_phase3_evaluation.py` |
| Mixed precision (bf16) on CPU | speed only | `--amp` (≈ 1.8× faster on CPU; automatic fp16 on a GPU) |

The baseline code was **not** rewritten. `src/models/trainer.py` gained a few optional fields (`architecture`, `pos_weight_override`, `amp`, `run_name`) whose defaults reproduce Phase 2 exactly. Old checkpoints still load.

### 2.3 Decoder and training details
* Decoder: 5 blocks of bilinear ×2 upsampling → concatenate encoder skip → 2 × (3×3 conv, BatchNorm, ReLU), with decoder widths 256/128/64/32/16. Dropout 0.1 on the deepest features. 1×1 output conv → logits.
* Loss: 0.5 Dice + 0.5 BCE (pos_weight 1.0). AdamW (lr 5e-4, weight decay 1e-4), cosine schedule, 15 epochs, batch 8, early-stopping patience 6. Same augmentation and same stratum sampler as Phase 2.
* Hardware: 4-core CPU, no GPU. About 22–29 min per ResNet-34 run and about 0.12 s inference per image.

---

## 3. Development on the validation split only

### 3.1 Candidate experiments (seed 42)
To show **which** change helps, two controls were trained with the same settings:

| Run | Architecture | Pretrained | Input | pos_weight | Params | Best val Dice (%) |
|---|---|---|---|---|---|---|
| Phase 2 baseline | U-Net | – | 128×192 | 2.269 | 491,729 | 97.01* |
| E3 | U-Net | – | 256×384 | 1.0 | 491,729 | 97.05 |
| E2 | ResNet-34 U-Net | no (scratch) | 256×384 | 1.0 | 24,429,969 | 97.39 |
| **E1** | ResNet-34 U-Net | **ImageNet** | 256×384 | 1.0 | 24,429,969 | **97.69** |

\*value stored in the checkpoint (best epoch 14). Full log: `reports/phase3_training_runs.csv`.

### 3.2 Threshold calibration and model choice (validation, n = 149)
For every candidate the Phase 2 threshold sweep (0.30–0.70) was run on validation. The winner is the model with the lowest validation mean AD at its own selected threshold. Source: `reports/phase3_val_model_selection.csv`.

| Candidate | AD at 0.5 (mm) | MD at 0.5 (mm) | Selected threshold | **AD selected (mm)** | MD selected (mm) | AD > 5 mm |
|---|---|---|---|---|---|---|
| Phase 2 baseline (seed 42) | 2.77 | +2.05 | 0.65 | 2.20 | +0.41 | 14 |
| E3 U-Net 256×384 | 2.47 | +1.15 | 0.60 | 2.31 | +0.31 | 15 |
| E2 ResNet-34 scratch | 2.15 | +0.75 | 0.60 | 2.02 | −0.32 | 10 |
| **E1 ResNet-34 pretrained** | **2.03** | +0.96 | 0.60 | **1.89** | +0.13 | 11 |

What this shows:
* Higher resolution alone (E3) helps at 0.5 but **not** after calibration (2.31 vs 2.20 mm). The small network cannot use the extra detail.
* A bigger encoder helps (E2: 2.02 mm), and **ImageNet pretraining helps more** (E1: 1.89 mm). This is the transfer-learning effect.
* pos_weight 1.0 halves the bias at 0.5 (+0.96 vs +2.05 mm), and the threshold removes most of the rest.

**Decision 1 (validation):** E1, the pretrained ResNet-34 U-Net.

### 3.3 Seeds and ensemble (validation)
E1 was retrained with seeds 43 and 44, and each seed got its own validation threshold:

| | Seed 42 | Seed 43 | Seed 44 | Mean of single seeds | **3-seed ensemble** |
|---|---|---|---|---|---|
| Val AD selected (mm) | 1.89 | 1.73 | 1.77 | 1.80 | **1.74** |
| Threshold | 0.60 | 0.55 | 0.55 | – | 0.55 |

**Decision 2 (fixed before testing):** use the ensemble if its validation AD is below the mean of the single seeds, because it does not depend on a lucky seed. 1.74 < 1.80, so the **final model is the 3-seed ensemble with threshold 0.55**. Picking seed 43 alone, which has the best validation score, would be seed cherry-picking, so it was not done.

---

## 4. Final evaluation on the held-out test split (n = 153)

Everything below was computed **once**, after Decisions 1 and 2 were frozen. The Phase 2 numbers are reproduced exactly by the new evaluation code (AD 2.83, MD +1.65). That confirms both models went through the same pipeline: native-resolution probabilities → threshold → 7×7 closing → fill → largest component → `cv2.fitEllipse` → Ramanujan HC in mm.

Files: `reports/phase3_test_summary.csv`, `phase3_test_pixel_summary.csv`, `phase3_test_by_trimester.csv`, `test_biometric_predictions_<label>.csv`, `test_pixel_metrics_per_image_<label>.csv`, `phase3_test_statistical_summary.csv`, `phase3_test_paired_wilcoxon.csv`.

### 4.1 Biometric metrics
| Model | DSC ellipse (%) | HD (mm) | HD95 (mm) | AD (mm) | Median AD | MD (mm) |
|---|---|---|---|---|---|---|
| Phase 2 baseline, threshold 0.5 (as reported) | 97.16 ± 2.40 | 1.70 ± 1.12 | 1.56 | 2.83 ± 2.65 | 2.24 | +1.65 ± 3.51 |
| Phase 2 baseline + validation threshold 0.65 | 97.15 ± 2.28 | 1.71 ± 1.15 | 1.57 | 2.44 ± 2.38 | 1.54 | −0.09 ± 3.42 |
| **Phase 3 final (ensemble, 0.55)** | **97.52 ± 4.49** | **1.40 ± 1.11** | **1.28** | **2.08 ± 2.59** | **1.51** | **+0.12** ± 3.32 |

**Overestimation (open item from the Phase 2 review), now tested on the test set:**
* Applying the validation threshold to the *baseline* changes its bias from +1.65 to −0.09 mm, and its proportional bias disappears (slope 0.85 → −0.01 mm per 100 mm).
* The final model has bias +0.12 mm (95 % CI −0.41 to +0.61).
* The two worst Phase 2 cases improved: 999_HC went from +16.0 to +8.9 mm and 962_HC from +15.0 to +9.6 mm.

### 4.2 Statistics (bootstrap 5,000 resamples, seed 42)
| | Phase 2 baseline (0.5) | Baseline + val threshold | Phase 3 final |
|---|---|---|---|
| AD 95 % CI (mm) | 2.44–3.26 | 2.09–2.84 | **1.72–2.53** |
| Bland-Altman bias (mm) | +1.65 | −0.09 | +0.12 |
| 95 % limits of agreement (mm) | −5.24 to +8.54 | −6.79 to +6.62 | −6.38 to +6.63 |
| Proportional bias (mm / 100 mm, p) | +0.85 (p = 0.034) | −0.01 (p = 0.99) | +0.73 (p = 0.052) |
| Relative error (%) | 1.88 | 1.65 | **1.45** |

Paired Wilcoxon signed-rank tests on the same 153 images:

| Comparison | AD | DSC ellipse | HD |
|---|---|---|---|
| Final vs. Phase 2 baseline (0.5) | p = 8.6 × 10⁻⁸ | p = 4.8 × 10⁻¹¹ | p = 3.7 × 10⁻⁸ |
| Final vs. baseline + validation threshold | p = 7.0 × 10⁻⁵ | p = 1.4 × 10⁻¹² | p = 6.3 × 10⁻⁹ |

So the gain is not only from the threshold: the new network also places the boundary better (HD 1.71 → 1.40 mm).

### 4.3 By trimester
| Trimester (n) | Model | DSC (%) | HD (mm) | AD (mm) | MD (mm) | Relative error (%) |
|---|---|---|---|---|---|---|
| 1st (30) | Phase 2 baseline | 94.46 | 1.57 | 2.70 | +1.27 | 3.95 |
| | **Phase 3 final** | **94.98** | **1.23** | **2.33** | −0.74 | **3.43** |
| 2nd (96) | Phase 2 baseline | 97.93 | 1.37 | 2.27 | +1.57 | 1.29 |
| | **Phase 3 final** | **98.16** | **1.22** | **1.63** | +0.33 | **0.92** |
| 3rd (27) | Phase 2 baseline | 97.41 | 3.00 | 4.99 | +2.39 | 1.67 |
| | **Phase 3 final** | **98.07** | **2.22** | **3.38** | +0.33 | **1.15** |

The largest improvement is in the 3rd trimester (AD −1.6 mm), which is what the higher resolution was meant to fix. The 1st trimester is still the hardest in *relative* terms (3.4 %).

### 4.4 Seed variability (open item from the Phase 2 review)
Test results over seeds 42, 43 and 44, each model trained from scratch with the given seed:

| Model (3 seeds) | DSC ellipse (%) | HD (mm) | AD (mm) | MD (mm) |
|---|---|---|---|---|
| Phase 2 raw_norm, threshold 0.5 | 97.20 ± 0.12 | 1.61 ± 0.10 | 2.99 ± 0.40 | +2.16 ± 0.70 |
| Phase 2 despeckled, threshold 0.5 | 97.07 ± 0.33 | 1.63 ± 0.08 | 3.09 ± 0.32 | +2.26 ± 0.40 |
| Phase 2 raw_norm + own validation threshold | 97.15 ± 0.16 | 1.61 ± 0.09 | 2.35 ± 0.15 | −0.02 ± 0.48 |
| **Phase 3 ResNet-34 pretrained, single seeds** | **97.44 ± 0.35** | **1.40 ± 0.08** | **1.99 ± 0.07†** | +0.10 ± 0.18 |
| Phase 3 final ensemble (one model) | 97.52 | 1.40 | 2.08 | +0.12 |

† Seed 44 found **no head at all** on `10_2HC.png` (empty mask, no ellipse). Its AD is therefore over 152 images, and this case is counted as a failure in Section 6.

* The Phase 3 improvement is much larger than the seed spread (AD 1.99 ± 0.07 vs 2.99 ± 0.40 mm, or vs 2.35 ± 0.15 mm with calibration). It does not depend on the seed.
* The ensemble is **not** better than an average single seed on the test set (2.08 vs 1.99 mm). Its mean is pulled up by `10_2HC.png`: the ensemble's error there is −25.5 mm, while seeds 42 and 43 alone had −9.4 and −4.3 mm. Without that image, the ensemble AD is 1.92 mm, similar to the single seeds (1.91–2.01). We report this honestly. The ensemble was chosen on validation and we do not change that choice after seeing the test set.

**Despeckling, re-tested per seed** (paired Wilcoxon on AD, raw_norm vs despeckled, same seed; `reports/phase3_seed_raw_vs_despeckled_wilcoxon.csv`):

| Seed | AD raw_norm (mm) | AD despeckled (mm) | p | Better arm |
|---|---|---|---|---|
| 42 (Phase 2 models) | 2.83 | 3.27 | 0.0016 | raw_norm |
| 43 | 2.70 | 2.72 | 0.998 | none |
| 44 | 3.45 | 3.27 | 0.015 | despeckled |

**Correction to the Phase 2 conclusion:** the Phase 2 statement "despeckling increases HC error (p = 0.0016)" is true for the seed-42 pair of models only. Across seeds, the difference changes direction, and the mean over seeds is almost equal (2.99 vs 3.09 mm). The right conclusion is that **Perona-Malik despeckling gives no consistent benefit for this task**, so the simpler raw_norm input is kept. That is not the same as "despeckling is harmful". This is exactly the limitation raised in the Phase 2 review: one training run per arm.

### 4.5 Pixel-level metrics (test, pooled and per image)
| Model | Sensitivity | Specificity | Precision | F1 | Band specificity | Pooled AUC | **Per-image AUC (mean ± SD, min)** | Per-image Dice |
|---|---|---|---|---|---|---|---|---|
| Phase 2 baseline (0.5) | 97.65 | 98.70 | 96.91 | 97.28 | 97.66 | 0.99897 | 0.99911 ± 0.00094, min 0.99117 | 96.82 ± 2.73 |
| Baseline + val threshold | 96.74 | 99.10 | 97.81 | 97.27 | 98.37 | 0.99897 | (same probabilities) | 96.78 ± 2.95 |
| **Phase 3 final** | 97.54 | **99.23** | **98.14** | **97.84** | **98.61** | **0.99929** | **0.99939 ± 0.00076, min 0.99397** | **97.36 ± 4.66** |

**Per-image AUC (open item from the Phase 2 review):** it is computed per image with the same streaming-histogram method (`auc_roc` column in `test_pixel_metrics_per_image_<label>.csv`). Even per image, AUC is close to 1 for every model. Most background pixels in each image are far from the head and easy to reject, so AUC is not a useful way to tell these models apart. The informative pixel metrics are **band specificity** (background next to the skull: 97.66 → 98.61 %) and **per-image Dice**. The larger per-image Dice SD of the final model comes from the single hard case `10_2HC.png`.

### 4.6 Comparison with the reference papers
| Method | Test set | DSC (%) | AD (mm) | 1st / 2nd / 3rd trimester AD (mm) |
|---|---|---|---|---|
| van den Heuvel et al. 2018 (random forest + Hough) | official HC18, n = 335 | 97.0 | 2.80 | 3.10 / 2.40 / 4.80 |
| Sobhaninia et al. 2019 (multi-task LinkNet) | official HC18, n = 335 | 96.84 | 2.12 | – |
| Phase 2 baseline | internal, n = 153 | 97.16 | 2.83 | 2.70 / 2.27 / 4.99 |
| **Phase 3 final** | internal, n = 153 | **97.52** | **2.08** (CI 1.72–2.53) | **2.33 / 1.63 / 3.38** |

On our internal test set, the final model is now numerically **better than van den Heuvel** (2.80 mm is above our upper CI of 2.53 mm). It is **similar to Sobhaninia** (2.12 mm lies inside our CI).

**Limitation (open item from the Phase 2 review):** this is still not a head-to-head comparison. The official HC18 test images (n = 335) have **no public annotations**: results can only be obtained by submitting predictions to the HC18 grand-challenge website. A like-for-like comparison would require that submission, which is the recommended next step (Section 7).

---

## 5. Explainability

### 5.1 Methods (`src/explainability/`)
* **Seg-Grad-CAM** (Vinogradova et al., 2020): Grad-CAM for segmentation. The score is the **sum of output logits over a region**, and the gradients of that score are averaged over each feature map of the chosen layer to weight it. Two regions were used:
  * the predicted head mask ("what makes the network say *head*?");
  * a thin ring on the predicted contour ("what drives the *boundary*?", which is what HC depends on).

  Layer: `encoder.layer3` (stride 16), a compromise between meaning and spatial detail.
* **Occlusion sensitivity on HC** (model-agnostic): a 32×32 grey patch is slid over the input (stride 16). For each position the **full postprocessing chain** is re-run, and the change in the *measured HC in mm* is recorded. This explains the clinical output directly, not a pixel score.
* Grad-CAM explains one network, so it was run on the seed-42 member of the ensemble (threshold 0.60).

Figures: `reports/figures/phase3_gradcam_phase3_s42.png` and `reports/figures/phase3_occlusion_phase3_s42.png`. Tables: `reports/phase3_gradcam_energy_phase3_s42.csv` and `reports/phase3_occlusion_phase3_s42.csv`.

### 5.2 Findings
* **Where the network looks:** for the final model, 99.9 % of the Seg-Grad-CAM energy lies inside the head region (GT bounding box + 20 %), which covers only about 68 % of the image. For the Phase 2 baseline (layer `enc4`, `reports/figures/phase3_gradcam_raw_norm.png`) the share is 86 %. The baseline map often lights up bright structures *below* the head, such as the uterine wall and placenta. Because the layers differ, this is a qualitative observation, not a strict comparison.
* **Which features:** the heat sits mostly on **intracranial structures** (midline, choroid plexus and the near or far skull wall) rather than evenly along the whole skull. The network seems to recognise "a fetal head" from its inner anatomy and then place the boundary.
* **Failures:** on `859_HC.png` (an under-estimate) the boundary map is almost empty except for a spot in the image corner. Nothing in the image strongly supports the boundary the network drew. On `10_2HC.png` the map focuses on the wrong blob, next to the true head.
* **Occlusion:** for good cases, masking any single patch changes HC by at most 1–5 mm, and about 91–98 % of the sensitivity lies in the head region. For `10_2HC.png`, one patch changes HC by up to 48 mm and only 25 % of the sensitivity is in the head region. That prediction is **unstable**, which is a useful warning signal (Section 6.3).

### 5.3 Limitations of these explanations
* The heatmaps show **where the output of this network is sensitive**. They **do not prove that the model is clinically correct**, and a plausible-looking map does not mean the measurement is right. For example, 999_HC has a plausible map and still an error of +8.9 mm.
* Grad-CAM depends on the chosen layer and is coarse (stride 16). Occlusion depends on the patch size and fill value.
* No radiologist checked whether the highlighted structures are the ones a sonographer would use.

---

## 6. Error analysis (final model, test split)

### 6.1 Definition and counts
An image is a failure if **AD > 5 mm**, **relative error > 3 %**, or **ellipse DSC < 90 %** (fixed in Phase 2). Source: `reports/phase3_error_analysis_phase3_final.csv` and `reports/phase3_error_categories_phase3_final.csv`. Figure: `reports/figures/phase3_failure_cases_phase3_final.png`.

| | Phase 2 baseline | Phase 3 final |
|---|---|---|
| Any failure | 31 | **13** |
| AD > 5 mm | 22 | 8 |
| Relative error > 3 % | 20 | 8 |
| DSC < 90 % | 5 | 1 |

### 6.2 Failure groups and causes
Every failure was assigned measurable descriptors: GT HC < 100 mm, head touching the border, extra blobs before "largest component", skull-ring/brain brightness ratio in the lowest test quartile, gap between mask DSC and ellipse DSC, and sign of the error. Each failure was also inspected visually.

**A. Atypical image: wrong structure segmented (1 case, `10_2HC.png`, 1st trimester).**
* GT 62.3 mm, prediction 36.8 mm (−25.5 mm, DSC 44 %).
* The image shows a small, low-contrast head beside the fetal body, and the skull ring is not visible as a bright ellipse (skull/brain contrast 0.69, the lowest group).
* All models struggle here. Seed 44 predicts no head at all, and the Phase 2 despeckled model reached a DSC of 23 %.
* Cause: the image does not look like the typical standard transthalamic plane that dominates the training data.

**B. Small 1st-trimester heads failing only the relative-error rule (5 cases: `1_HC`, `76_2HC`, `158_3HC`, `117_HC`, `114_2HC`).**
* The absolute errors are small (2.6–4.1 mm), but on a 44–85 mm head this is 3.3–9.1 %.
* 4 of 5 have low skull contrast: the skull is thin and not yet strongly echogenic.
* A 1-pixel boundary shift is a large fraction of a small perimeter.

**C. Large heads with one side of the skull missing or faint (7 cases: `962_HC`, `999_HC`, `672_HC`, `918_HC`, `807_HC`, `950_HC`, and `949_2HC` just above 5 mm).**
* AD is 5–10 mm, but the relative error is mostly under 3–4.6 % and DSC is above 95 %.
* On one side the skull is shadowed (acoustic shadow from the near skull or limbs), drops out, or leaves the sector (e.g. the left side of 999_HC and 672_HC, and the right side of 807_HC).
* There, the network and the annotator interpolate the missing arc differently. Over-estimates (962, 999, 672) follow an outer echo; under-estimates (918, 807, 950) cut the faint arc short.
* Because HC grows with head size, a few-millimetre disagreement on a 300 mm head is a typical 3rd-trimester error and close to inter-observer variability.

**Not observed:** no failure had extra false-positive blobs and no head touched the image border, so the postprocessing step "keep largest component" and the border-point option were not the cause. Only one failure (10_2HC) had a non-elliptical mask.

### 6.3 Clinical implications
* **Gestational-age dating in the 1st trimester:** a 3–4 mm error on a 60–80 mm head is a relative error of up to 9 %. That could shift a dating estimate by several days, so small heads need manual confirmation or a CRL-based estimate. In practice, HC is not the main dating parameter in early pregnancy.
* **Growth assessment in the 3rd trimester:** an error of ±6–10 mm (about 2–3 %) can move a fetus across a growth-chart percentile line, for example 10th ↔ 50th on Verburg et al. 2008 charts near term. A borderline small-for-gestational-age or macrocephaly call should therefore not rely on a single automatic measurement.
* **Silent failure (Case A):** an automatic system must never report a confident number for an image like 10_2HC. Useful safety checks found here:
  * empty or very small masks (seed 44);
  * low mask–ellipse agreement;
  * a large occlusion sensitivity or disagreement between ensemble members. On 10_2HC the members gave 53.0 mm, 58.0 mm and no head at all.

  Such images should be flagged for manual measurement.
* **Bias matters as much as spread:** the Phase 2 model was systematically +1.65 mm too large, so every fetus would look slightly bigger. The final model's bias is +0.12 mm (CI includes 0), so errors no longer accumulate in one direction.
* The limits of agreement (about ±6.5 mm) are still wider than typical inter-observer variability reported for experienced sonographers. That is another reason the tool should assist a sonographer, not replace one.

---

## 7. Limitations and future work
1. **Internal test set only.** The official HC18 test labels are not public. Next step: submit the 335 official test predictions to the HC18 grand-challenge for a true head-to-head comparison.
2. **CPU-only training** limited the number of epochs (15). Validation Dice was still rising at epoch 15 for all three seeds, so longer training on a GPU may help further. The code switches to the GPU automatically.
3. **Quality control:** add an automatic "reject or flag" rule (empty mask, ensemble disagreement, low skull contrast), and tune it on validation.
4. **Boundary-aware training:** a contour or distance loss, or direct ellipse regression as in Sobhaninia et al. 2019, could help the shadowed-skull cases in group C.
5. **Explainability validation:** have a clinician rate whether the highlighted regions are meaningful.
6. **Optional clinical module (`src/clinical/`):** a GUI comparing predicted HC against Verburg et al. 2008 percentiles. This is optional in the brief and was not built. HC18 has no gestational-age labels, so it could not be validated here.
7. **Checkpoint storage:** to fit the project into one archive, the three final ResNet-34 checkpoints are stored with float16 weights (49 MB instead of 98 MB each). They are loaded back into float32 automatically. Re-running the test evaluation with these files gives the same results to two decimals (largest per-image HC difference 0.035 mm). The comparison-only checkpoint `p3_e2_resnet34_scratch_s42.pt` is not included in the archive for the same size reason.
8. **Small numeric note:** the Phase 3 evaluation stores probability maps as float16 to save memory, as the Phase 2 calibration code already did. This changes Phase 2 p-values only in the 3rd decimal (e.g. 0.00158 vs 0.00162); all means agree to 0.01 mm.

---

## 8. How to reproduce (from the repository root)
```bash
# 1) train (fixed seeds; ~25 min per ResNet-34 run on CPU, a few minutes on GPU)
python src/models/run_phase3_training.py --arch resnet34_unet --pretrained    --height 256 --width 384 --epochs 15 --lr 5e-4 --batch-size 8 --pos-weight 1.0 --amp --seed 42 --run-name p3_e1_resnet34_pre_s42
python src/models/run_phase3_training.py --arch resnet34_unet --no-pretrained --height 256 --width 384 --epochs 15 --lr 5e-4 --batch-size 8 --pos-weight 1.0 --amp --seed 42 --run-name p3_e2_resnet34_scratch_s42
python src/models/run_phase3_training.py --arch baseline_unet --height 256 --width 384 --epochs 18 --lr 2e-3 --batch-size 16 --pos-weight 1.0 --seed 42 --run-name p3_e3_unet256_s42
#    seeds 43 / 44: same E1 command with --seed 43 / 44 and run names p3_e1_resnet34_pre_s43 / _s44
#    baseline seeds: --arch baseline_unet --arm {raw_norm,despeckled} --height 128 --width 192 --epochs 18 --lr 2e-3 --batch-size 16 --patience 7 --seed {43,44} --run-name p2_baseline_{arm}_s{seed}

# 2) VALIDATION: threshold calibration + model selection
python src/evaluation/run_phase3_evaluation.py select --models p2_baseline=baseline_unet_raw_norm.pt p3_e1=p3_e1_resnet34_pre_s42.pt p3_e2=p3_e2_resnet34_scratch_s42.pt p3_e3=p3_e3_unet256_s42.pt
python src/evaluation/run_phase3_evaluation.py select --models phase3_s42=p3_e1_resnet34_pre_s42.pt phase3_s43=p3_e1_resnet34_pre_s43.pt phase3_s44=p3_e1_resnet34_pre_s44.pt phase3_ensemble=p3_e1_resnet34_pre_s42.pt,p3_e1_resnet34_pre_s43.pt,p3_e1_resnet34_pre_s44.pt

# 3) TEST (once): final model, its single seeds, and the baselines
python src/evaluation/run_phase3_evaluation.py test --models phase3_final=p3_e1_resnet34_pre_s42.pt,p3_e1_resnet34_pre_s43.pt,p3_e1_resnet34_pre_s44.pt phase3_s42=p3_e1_resnet34_pre_s42.pt phase3_s43=p3_e1_resnet34_pre_s43.pt phase3_s44=p3_e1_resnet34_pre_s44.pt --fixed-threshold phase3_final:0.55
python src/evaluation/run_phase3_evaluation.py test --models p2_raw_s42_t050=baseline_unet_raw_norm.pt p2_baseline=baseline_unet_raw_norm.pt --fixed-threshold p2_raw_s42_t050:0.5
python src/evaluation/run_statistics.py --arms p2_raw_s42_t050 p2_baseline phase3_final --reference p2_raw_s42_t050 --output-prefix phase3_

# 4) explainability and error analysis
python src/explainability/run_explainability.py --checkpoint p3_e1_resnet34_pre_s42.pt --label phase3_s42 --threshold 0.60
python src/evaluation/run_error_analysis.py --label phase3_final --checkpoints p3_e1_resnet34_pre_s42.pt p3_e1_resnet34_pre_s43.pt p3_e1_resnet34_pre_s44.pt --threshold 0.55
```
The threshold 0.55 for `phase3_final` is the one stored in `reports/val_threshold_selection_phase3_ensemble.json` (selected on validation).

## References
* van den Heuvel T. L. A. et al. (2018). Automated measurement of fetal head circumference using 2D ultrasound images. *PLoS ONE* 13(8).
* Sobhaninia Z. et al. (2019). Fetal ultrasound image segmentation for measuring biometric parameters using multi-task deep learning. *EMBC 2019*.
* Vinogradova K., Dibrov A., Myers G. (2020). Towards interpretable semantic segmentation via gradient-weighted class activation mapping. *AAAI 2020* (student abstract).
* He K. et al. (2016). Deep residual learning for image recognition. *CVPR 2016*.
* Verburg B. O. et al. (2008). New charts for ultrasound dating of pregnancy and assessment of fetal growth. *Ultrasound Obstet Gynecol* 31(4).
