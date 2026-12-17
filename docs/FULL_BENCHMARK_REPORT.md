# Full Benchmark Report (`full_vdiff_qwen3vl_2b` — `17,752` GPU Evaluations)

Completed: 2026-12-15
Model: `Qwen/Qwen3-VL-2B-Instruct` (`bfloat16`, frozen weights, `0` fine-tuning, `temperature = 0`)
Hardware: Local NVIDIA GeForce RTX 3070 (`4.38 GiB` peak VRAM)
Raw checkpoints: `results/runs/full_vdiff_qwen3vl_2b.jsonl` (`17,752` lines = `2,536` pairs $\times$ `7` arms) & `results/runs/full_vdiff_qwen3vl_2b_vit_probe.jsonl` (`2,536` 25-stage probes)
Verified summary JSON: `results/audits/full_vdiff_qwen3vl_2b_summary.json`

---

## 1. Main 7-Arm Results Across All 4 Evaluation Suites (`N = 2,536` Pairs)

All `VDiff-Bench` intervals are **2,000-resample pair-clustered 95% bootstrap CIs** over `1,543` distinct image pairs (matching `arXiv:2609.06245`). Every visual arm (`B0`, `B1`, `B2`, `B3a`, `B3`, `DeltaGate`) uses the **exact same closing Appendix B instruction** (zero prompt-wording confound).

| Arm | Official `VDiff-Bench` (`1,756`) `[95% CI]` | Semantic (`1,087`) | Low-Level (`669`) | False `"No-Diff"` (%) | True-Neg Spec. (`300`) | **Balanced Acc** (`Changed + TN`) | 2px-Jitter Neg Spec. (`300`) | 2px-Jitter Changed (`180`) | **Jitter Balanced Acc** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_text` (Blind Options Only) | `37.19` `[34.73, 39.55]` | `42.96` | `27.80` | `4.04` | `3.67` | `20.43` | `3.67` | `46.11` | `24.89` |
| `B0` (Official Vanilla 2-Image) | `44.76` `[42.28, 47.29]` | `59.52` | **`20.78`** | `25.68` | **`67.00`** | `55.88` | **`53.00`** | `61.11` | `57.06` |
| `B1_pixel_roi` (Uncalibrated OpenCV `\|I_A-I_B\|` Crop) | `50.34` `[47.67, 52.92]` | `60.63` | `33.63` | `14.07` | **`51.00`** (`-16.00`) | **`50.67` (`-5.21`)** | **`37.33`** (`-15.67`) | `62.22` | **`49.78` (`-7.28`)** |
| `B2_vit_roi` (Gated ViT-Patch ROI Only) | `46.81` `[44.23, 49.27]` | **`62.19`** | `21.82` | `23.97` | **`67.00`** (`0.00` loss) | `56.91` | **`53.00`** (`0.00` loss) | `62.78` | `57.89` |
| `B3a_patch1to1_only` (Gated 1:1 Native Patch, *No* Readout) | `46.64` `[44.12, 49.19]` | `59.61` | **`25.56`** | `21.75` | **`67.00`** | `56.82` | **`53.00`** | `61.11` | `57.06` |
| `B3_lowlevel` (Gated Pre-Invariance Readout + 1:1 Patch) | `63.84` `[61.36, 66.30]` | `59.80` | **`70.40`** | `7.86` | **`67.00`** (`0.00` loss) | `65.42` | **`53.00`** (`0.00` loss) | `61.67` | `57.34` |
| **`DeltaGate` (Ours — Full Calibrated Dual-Stream)** | **`65.89` `[63.30, 68.33]`** | **`62.47`** | **`71.45`** | **`6.15`** | **`67.00`** (`0.00` loss) | **`66.45` (`+10.57`)** | **`53.00`** (`0.00` loss) | **`63.33`** | **`58.17` (`+8.39` vs `B1`)** |

---

## 2. Three Key Scientific Proofs From the Full 1,756-Question Table

1. **Why Simple OpenCV Pixel Subtraction (`B1_pixel_roi`) Fails as a Real System:**
   With an identical prompt, uncalibrated OpenCV `|I_A - I_B|` cropping appears `+5.58%` higher than `B0` on changed-only `VDiff-Bench` (`50.34%` vs `44.76%`), **only because it triggers massive false alarms on unchanged images** — crashing True-Negative Specificity by **`-16.00 pts`** (`67.00% -> 51.00%`) and 2px-Jitter Specificity by **`-15.67 pts`** (`53.00% -> 37.33%`), so **Balanced Accuracy drops `-5.21 pts` below doing nothing (`50.67%` vs `55.88%`)**. By contrast, `DeltaGate` calibrates zero-leakage null gates purely on single-image perturbations, achieving **`0.00%` specificity loss** on both exact True-Negatives (`67.00%`, `0.0%` false triggers) and 2px-Jitter Negatives (`53.00%`) while boosting **Balanced Accuracy to `66.45%` (`+10.57 pts` over `B0`, `+15.78 pts` over OpenCV `B1`)**.

2. **Causal Proof That Deep-ViT Invariance — Not Downsampling — Causes Low-Level Blindness (`B3a` vs. `B3`):**
   Feeding un-downsampled **1:1 native-pixel patches** back into `Qwen3-VL` without pre-invariance readout (`B3a_patch1to1_only`) barely lifts Low-Level accuracy from `20.78% -> 25.56%` (`Texture: 9.04% -> 9.60%`, `Whole Color: 12.93% -> 17.69%`, `Illumination: 34.87% -> 31.28%`). Only `Noise/Resolution` partially benefits from 1:1 pixels (`24.00% -> 44.67%`). Why? Because even native 1:1 pixels pass through the **same augmentation-invariant ViT + per-token LayerNorm `PatchMerger`**, which strips chromatic, luminance, and smoothing differences again. Pairing calibrated pre-compression readout (`B3_lowlevel` / `DeltaGate`) jumps Low-Level accuracy from **`25.56% -> 71.45%` (`+50.67 pts` over `B0`)**.

3. **4x Parameter Efficiency Without Updating a Single Weight:**
   On the full `1,756`-question `VDiff-Bench`, frozen `Qwen3-VL-2B-Instruct` + `DeltaGate` (**`65.89%`**) outperforms published 7–8B open-weight VLMs from Table 3 of `arXiv:2609.06245`:
   - Beats `LLaVA-OneVision-Qwen2-7B` (`35.8%`) by **`+30.09 pts`**
   - Beats `InternVL3.5-8B` (`48.9%`) by **`+16.99 pts`**
   - Beats `Qwen3-VL-8B` (`58.0%`) by **`+7.89 pts`**

---

## 3. Full Per-Category Accuracy Across All 1,756 Questions (`0 / 10` Categories Regressed)

| Category (`N`) | Group | `B_text` | `B0` (Vanilla) | `B1_pixel_roi` | `B2_vit_roi` | `B3a_1to1_only` | `B3_lowlevel` | **`DeltaGate` (Ours)** | **Gain vs. `B0`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OCR (`221`) | Semantic | 42.53 | 61.99 | 64.71 | **66.97** | 61.99 | 61.99 | **66.97** | **+4.98** |
| Appear / disappear (`201`) | Semantic | 39.30 | 39.30 | 40.30 | 43.28 | 40.30 | 39.80 | **43.78** | **+4.48** |
| Change of position (`158`) | Semantic | 35.44 | 48.10 | 50.63 | **50.63** | 48.10 | 48.10 | **50.63** | **+2.53** |
| Substitution and size (`199`) | Semantic | 55.78 | 59.30 | 63.82 | **61.81** | 58.79 | 59.30 | **61.81** | **+2.51** |
| Change of color — regional (`170`) | Semantic | 28.82 | 78.24 | 78.24 | 78.82 | 78.24 | 79.41 | **80.00** | **+1.76** |
| Change of motion (`138`) | Semantic | 56.52 | **75.36** | 68.84 (`-6.52`) | **75.36** | **75.36** | **75.36** | **75.36** | `0.00` |
| **Change of texture (`177`)** | Low-Level | 16.95 | **9.04** | 12.43 | 9.60 | 9.60 | 75.14 | **75.71** | **+66.67** |
| **Change of noise / res. (`150`)** | Low-Level | 28.00 | **24.00** | 56.00 | 24.00 | 44.67 | **76.67** | **76.67** | **+52.67** |
| **Change of color — whole (`147`)** | Low-Level | 42.18 | **12.93** | 29.93 | 14.97 | 17.69 | 58.50 | **60.54** | **+47.61** |
| **Illumination (`195`)** | Low-Level | 26.67 | **34.87** | 38.46 | 36.41 | 31.28 | 70.26 | **71.79** | **+36.92** |

---

## 4. Mechanistic Law Across All `2,536` Probed Pairs (`results/figures/full_vdiff_qwen3vl_2b_vit_layer_survival.png`)

1. **Deep-ViT Invariance Submergence (`Panel a`):**
   In early ViT blocks (`Block 7`), genuine low-level changes (`0.0573`) produce **+96.7% stronger** representation shift than `2px Camera Jitter + JPEG q=85` on unchanged images (`0.0291`). By `Block 20` through `PatchMerger`, deep invariance submerges genuine low-level changes **below** the camera-jitter noise floor (`0.0692` vs. `0.0802` at `post_merger`, `-13.7%`), while semantic changes sit `+77.9%` above jitter (`0.1426`).
2. **Early-ViT (`B2–B7`) Spatial Peak Concentration vs. Deep Self-Attention Smearing (`Panel b`):**
   Spatial concentration (`Top-5% / Mean`) cleanly separates localized semantic edits (`~9.0–9.5`) from both 2px camera jitter and global low-level changes (`~2.5–3.3`) in **Early Blocks `B2–B7`** (`>3x` separation), before mid/deep global self-attention (`B11–B15`) smears patch activations across the background.

## 5. Exact Next Experiments Ready to Run
1. **Early-ViT (`Blocks 2–7`) vs. Mid-ViT (`Blocks 8–15`) ROI Localization Upgrade:** Test Panel (b)'s mechanistic prediction directly — shifting `B2_vit_roi` localization from `Blocks 8–15` to `Blocks 2–7` should further sharpen semantic localization (`Appear/Disappear`, `Position`, `OCR`) while keeping `0.0%` True-Negative false alarms.
2. **Cross-Scale & Cross-Benchmark Validation (`Qwen3-VL-8B` on Colab Pro L4/A100 + `VLM-SubtleBench`):** Verify that `DeltaGate` lifts `Qwen3-VL-8B` from its published `58.0%` into the `~80%+` proprietary frontier tier and generalizes zero-shot to `KRAFTON/VLM-SubtleBench` (industrial, medical, aerial subtle pairs).
