# Pre-Registered Experimental Protocol (`vlm-spot-the-difference`)

Date locked: 2026-12-14

## 1. Core Scientific Questions & Falsifiable Predictions

### Q1 — Mechanistic Diagnosis: *Where Does Cross-Image Difference Signal Die Inside Modern VLMs?*
Inspecting `Qwen3VLForConditionalGeneration` (`modeling_qwen3_vl.py`) reveals two structural bottlenecks:
1. **Isolated Vision Encoding + $32\times 32$ Spatial Merger:** `Qwen3VLVisionModel` runs all 24 ViT blocks (`0..23`) with isolated `cu_seqlens` per image (zero cross-image attention), then pools $2\times 2$ patches ($16\times 16 \to 32\times 32$ pixels per token). Small local edits occupy $<1\%$ of tokens and get diluted.
2. **`PatchMerger` Normalization + Deep Invariance Compression:** Even though `Qwen3-VL` injects `DeepStack` features (`ViT blocks 5, 11, 17`) into `LLM layers 0, 1, 2`, every merger applies per-token LayerNorm + spatial pooling, and deeper ViT blocks are pretrained for invariance to blur, noise, and chromatic shifts. By the time representations reach mid-to-late LLM cross-image comparison heads (`arXiv:2611.21539`), low-level/distributed differences (`Texture: 8.5%`, `Whole Color: 21.8%` on `Qwen3-VL-8B`) have collapsed toward zero, producing `74.0%–74.8%` `"no difference"` false negatives.

- **Falsifiable Check:** Compute normalized cross-image distance across all 24 ViT blocks (`0..23`) + post-merger output across all 10 `VDiff-Bench` categories vs. unchanged/nuisance controls. If low-level categories do *not* exhibit monotonic shallow-to-deep signal decay relative to semantic categories, Hypothesis Q1 is falsified.

---

### Q2 — Methodological Intervention: *Calibrated Dual-Stream Differential Grounding (`DeltaGate`)*
Can a **100% training-free** inference wrapper rescue subtle and low-level difference perception on frozen `Qwen3-VL` **without** inflating false alarms on truly unchanged or slightly jittered image pairs?

#### Baselines & Ablation Ladder
| ID | Method | What the VLM Sees | Purpose |
|---|---|---|---|
| `B_text` | Blind Text-Only | 4 option texts only (no images) | Audits option-phrasing bias (`VDiff-Bench` Table 3 control). |
| `B0` | Official Vanilla 2-Image | `(Image A, Image B)` + Appendix B prompt (`temp=0`) | Exact `VDiff-Bench` benchmark baseline. |
| `B1` | Raw Pixel-Diff ROI Zoom | `(Image A, Image B)` + native-res `(Crop A, Crop B)` from peak `\|I_A - I_B\|` box | Tests whether 3-line OpenCV pixel subtraction is already enough (`VLM-SubtleBench` ROI baseline). |
| `B2` | Gated ViT-Patch-Delta ROI Zoom | `(Image A, Image B)` + native-res `(Crop A, Crop B)` from mid-ViT patch divergence (gated by null threshold $\tau_{\text{loc}}$) | Isolates value of semantic ViT-patch localization over raw pixel subtraction (especially under micro-jitter/JPEG). |
| `B3` | Gated Pre-Invariance Low-Level Readout + 1:1 Detail Patch | `(Image A, Image B)` + calibrated pre-invariance stats ($\Delta\text{RGB}$, $\Delta Y$, high-freq Laplacian sharpness/noise ratio) + 1:1 native detail crop when gated by $\tau_{\text{glob}}$ | Isolates rescue of `Texture`, `Noise`, `Whole Color`, and `Illumination` signals stripped by deep ViT invariance. |
| `DeltaGate` | **Full Dual-Stream Calibrated Routing (Ours)** | Gate 0 abstains from intervention when below null thresholds $(\tau_{\text{loc}}, \tau_{\text{glob}})$; otherwise supplies synchronized ViT-Delta ROI crops and/or calibrated low-level residual grounding | Tests joint gain across all 10 categories + True-Negative Specificity + Micro-Jitter Robustness. |

---

## 2. Evaluation Suites & Anti-Cheat Metrics

1. **Suite 1 — Official `VDiff-Bench` (`N = 1,756`, 10 categories):**
   - Metrics: Overall Exact-Match Accuracy (%), Semantic Group Macro/Micro (%), Low-Level Group Macro/Micro (%), Per-Category Accuracy (%), `"No-Difference"` Distractor Rate (%), Pair-Clustered 95% Bootstrap CI.
2. **Suite 2 — True-Negative Unchanged Control Set (`N = 300` stratified across categories):**
   - Construction: `Image B = Image A` (`ground_truth` set to the `"no difference"` option of that item!).
   - Metric: **True-Negative Specificity (%)** = % correctly selecting `"no difference"` (`100% - False Alarm Rate`), plus **Balanced Accuracy = 0.5 * (Suite 1 Changed Accuracy + Suite 2 Unchanged Specificity)**.
3. **Suite 3 — Real-World Nuisance Jitter Suite (`N = 300`: 150 unchanged + 2px shift & JPEG q=85 vs. 150 localized changed + 2px shift & JPEG q=85):**
   - Purpose: Directly answers *"Why not raw OpenCV pixel subtraction?"* by testing alignment sensitivity.

## 3. Calibration Hygiene (Zero Test Leakage)
- Thresholds $(\tau_{\text{loc}}, \tau_{\text{glob}})$ are calibrated strictly from the **99th percentile of benign null pairs** (JPEG re-encode / 1–2px subpixel shift on single images — zero ground-truth labels from `VDiff-Bench` needed!).
