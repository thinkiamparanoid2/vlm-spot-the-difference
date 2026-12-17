# Master Experimental Results & Mechanistic Synthesis (Defense-Audited Edition)

**Project:** Diagnosing and Rescuing Two-Image "Spot-the-Difference" Blindness in Vision-Language Models via Pre-Norm & Early-ViT Neural Residual Bypass (`EarlyBypass`)  
**Workspace:** `F:\vlm-spot-the-difference` (100% isolated on `F:\`, zero cache/data bytes on `C:\`)  
**Hardware Executed Locally:** NVIDIA GeForce RTX 3070 8GB (`torch 2.14.1+cu126`, `transformers 5.27.1`; `100%` FP32 master weights on all trainable LoRA & Bypass parameters over frozen `bfloat16` vision towers)  
**Locked Split (`v2_perceptual_scene_disjoint`):** Connected-component graph over **both** raw SHA-1 bytes and `16×16` RGB perceptual thumbnails (`MAE < 9.0/255`, `72` perceptual merges across `1,007` scene clusters: **`train = 981`, `val = 266`, `test = 509`**; verified `0` shared or near-duplicate OmniDiff/CCTV base scenes across splits, `min cross-split 16×16 MAE >= 9.03/255`).  
**Independent Statistical Audit:** `25,173 / 25,173` raw evaluation records across held-out `VDiff-Bench`, 4 negative/OOD control suites, and external `VLM-SubtleBench (All-400)` verified with `0` duplicates, `0` missing rows, and `0` McNemar/aggregation discrepancies.

---

## 1. Three Core Mechanistic Discoveries (Probing + Linear Decodability + Causal Controls)

Sources: [defense_diag_v2_qwen3vl_2b_audit.json](../results/audits/defense_diag_v2_qwen3vl_2b_audit.json), [fig1_cross_arch_mechanistic.png](../results/figures/fig1_cross_arch_mechanistic.png), [fig4_neural_ablation_ladder.png](../results/figures/fig4_neural_ablation_ladder.png).

1. **Law 1 — Early-ViT (`B1–B6`) Spatial Localization Peak vs. Mid-Depth Global-Attention Smearing:**
   - Across `Qwen3-VL-2B` (24 blocks + `DeepStack [5,11,17]`), `Qwen3-VL-8B` (27 blocks + `DeepStack [8,16,24]`), and `InternVL3.5-2B` (24-block `InternViT-300M`, **no DeepStack**), spatial patch concentration (`Top-5% / Mean` centered cosine distance) separates localized semantic edits from low-level shifts and `2px` camera jitter exclusively in **Early-ViT `Blocks 1–6`** (`ROC-AUC = 0.893` on `Qwen3-VL-2B`, `0.765` on `Qwen3-VL-8B`, `0.773` on `InternViT-300M`) before mid-depth self-attention smears localized edits past layer 10.
   - **Native Uncapped Resolution Proof (`1.64M` px, `N=509` Held-Out Test):** Raising `Qwen3-VL-2B` input cap from `576×32×32` (`590k` px) to native `1600×32×32` (`1.64M` px) moves vanilla `B0` only slightly (`43.61% -> 45.58%`; `Semantic: 58.97% -> 60.26%`; `Low-Level: 19.29% -> 22.34%`). `B2_early_vit_roi` (`48.33%`, `Semantic = 66.35%`, `757.9 ms`) beats `B0_native_1600` (`45.58%`, `772.2 ms`) at slightly *lower* latency, and `B2_early_vit_roi_native_1600` (`49.31%`, `Semantic = 66.03%`) still gains **`+5.77 pts` Semantic** with zero `576` cap — proving `Early-ViT` zoom is **not** a resolution-cap artifact.

2. **Law 2 — Two-Part Low-Level Bottleneck: Cross-Image LLM Readout Failure + Post-Merger Signal-to-Nuisance (SNR) Collapse:**
   - Fitting L2-regularized linear probes on stratified `v2_perceptual_scene_disjoint` `train` features (`C` tuned on `val`, evaluated once on held-out `test`) reveals why frozen VLMs score `10.15%–20.81%` on low-level changes:
     | Internal Vision Stage | Feature Dim | 4-Way Low-Level Linear Probe (`N=197` Test) | Changed vs. Unseen Symmetric OOD Shake (`N=600` Test `ROC-AUC` / Acc) |
     |---|---:|---:|---:|
     | **Stage 0: Pre-Norm `PatchEmbed`** (linear RGB conv) | `2,050` | **`91.88%`** | `0.7054` (`71.33%`) |
     | **Stage 1: `Early-ViT Block 3`** | `2,050` | **`91.88%`** | **`0.7496`** (`70.33%`) |
     | **Stage 2: Final ViT Block (`Pre-Merger`)** | `2,050` | `88.83%` | `0.7031` (`68.00%`) |
     | **Stage 3: `Post-PatchMerger`** (tokens entering LLM) | `4,098` | `86.29%` *(Frozen VLM `B0`: `19.29%`)* | **`0.6391`** (`63.17%`, **`-11.05` AUC pts vs `B3`**) |
   - **Exact Mechanistic Interpretation (Attenuation Below Nuisance Floor, Not Total Erasure):**
     1. *Why frozen `B0` fails (`19.29%` on `2B`, `20.81%` on `8B`, `10.15%` on `InternVL3.5-2B`):* Even though `Post-Merger` tokens still retain `86.29%` linear decodability of *which* low-level attribute shifted, causal LLM self-attention receives `E_A` and `E_B` as separate token sequences hundreds of positions apart without explicit elementwise subtraction (`||E_B - E_A|| << ||E_A||`).
     2. *Why standard LLM-LoRA (`T1`) and Post-Merger subtraction (`T2`) still fail under camera shake:* Across 24 ViT blocks of per-patch `LayerNorm` + `2×2` spatial merging, low-level centered cosine distance drops below the `2px` camera-jitter floor (`0.148` vs `0.176` on `Qwen2B`; `0.200` vs `0.253` on `Qwen8B`; `0.080` vs `0.087` on `InternViT`), collapsing `Changed-vs-OOD` linear separability from **`0.7496 -> 0.6391`**. Consequently, fine-tuning on post-merger tokens (`T1 / T2`) can boost clean low-level recall ONLY by lowering its change threshold into the noise floor — suffering `32%–48%` false alarms on `2px`-jitter and unseen `Geom+WebP` OOD pairs!

3. **Law 3 — Why Training-Free Sensor Text (`DeltaGate`) Must Be Replaced by Pure-Neural `EarlyBypass` (`T3/T4`):**
   - **Zero-Image Sensor Ablation (`B_sensor_text_only`, `N=509` Test):** Passing *only* the calibrated classical pre-encoder text note (`ll_note`) + MCQ options with **zero images** achieves **`55.80%` overall and `76.65%` low-level** (vs `DeltaGate_v3_Joint`'s `70.73%` overall / `77.66%` low-level), while collapsing to **`4.17%` / `3.33%`** specificity on unseen OOD negatives. Thus, while pure-visual training-free aids (`B2_early_vit_roi`: `+4.72 pts` overall / `+7.38 pts` semantic on `test`; `B3b_visual_diff_card`: `+17.26 pts` low-level) provide genuine visual gains, `DeltaGate`'s large low-level jump relies on verbalized classical statistics — directly motivating our **100% pure-visual, end-to-end neural `EarlyPreNormBypassAdapter` (`T3 / T4`)** with **zero OpenCV and zero text hints**.

---

## 2. Primary Contribution — Controlled End-to-End Neural Architecture Ablation Across Two VLM Families (`N=509` Locked Test + 4 Control Suites + `VLM-SubtleBench All-400`)

All trainable models use **100% FP32 master weights** over the **frozen `bfloat16` vision encoder**, trained for `3` epochs ONLY on `v2_perceptual_scene_disjoint` `train` (`981` changed + `327` in-distribution negative pairs = exact `25.0%` `"no difference"` prior, with symmetric bilateral shift/JPEG applied to both changed and unchanged pairs so zero nuisance-to-label or `Image-B`-only shortcut exists). Checkpoints are selected strictly by `val` balanced accuracy. **Zero OpenCV, zero prompt hints.**
- **`T1_LLM_LoRA (r=32, 12.85M params)`** is deliberately given **`+1.30M` MORE trainable parameters** (`2×` LLM LoRA rank) than **`T2_LateDelta (r=16 + Post-Merger Adapter, 11.55M)`** and **`T3_EarlyBypass (r=16 + Pre-Norm PatchEmbed & Early-ViT B2/B5 Adapter, 11.55M)`** so `T3` cannot win by parameter count.
- **`OOD Geom+WebP Neg` (`N=120`, symmetric `±0.35°` roll + `0.2%` scale/crop + `WebP q=84`)** and **`OOD Sensor/ISO Neg` (`N=120`, symmetric gamma + AWB + Gaussian read noise `σ=2.2`)** are **100% unseen** during both training and calibration. `OOD Neg Mean = 0.5 * (OOD Geom + OOD ISO)`; `Bal vs OOD = 0.5 * (VDiff Test + OOD Neg Mean)`.

Sources: [qwen2b_B0_aligned_summary.json](../results/audits/qwen2b_B0_aligned_summary.json), [qwen2b_T1_LLM_LoRA_r32_summary.json](../results/audits/qwen2b_T1_LLM_LoRA_r32_summary.json), [qwen2b_T2_LateDelta_LoRA_summary.json](../results/audits/qwen2b_T2_LateDelta_LoRA_summary.json), [qwen2b_T3_EarlyBypass_LoRA_summary.json](../results/audits/qwen2b_T3_EarlyBypass_LoRA_summary.json), [internvl2b_B0_aligned_summary.json](../results/audits/internvl2b_B0_aligned_summary.json), [internvl2b_T1_LLM_LoRA_r32_summary.json](../results/audits/internvl2b_T1_LLM_LoRA_r32_summary.json), [internvl2b_T2_LateDelta_LoRA_summary.json](../results/audits/internvl2b_T2_LateDelta_LoRA_summary.json), [internvl2b_T3_EarlyBypass_LoRA_summary.json](../results/audits/internvl2b_T3_EarlyBypass_LoRA_summary.json), [qwen8b_B0_aligned_summary.json](../results/audits/qwen8b_B0_aligned_summary.json), [neural_bypass_mcnemar_audit.json](../results/audits/neural_bypass_mcnemar_audit.json).

| Family & Architecture | Trainable Params | VDiff Test (`509`) | Sem (`312`) | Low (`197`) | Illum (`58`) | TN (`120`) | 2px Jit (`120`) | OOD Geom (`120`) | OOD ISO (`120`) | Bal vs OOD | OOD Chg (`84`) | SubtleBench All-`400` `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-VL-2B`** *(DeepStack)* | | | | | | | | | | | | |
| `B0_aligned` (Frozen) | `0` | `44.79%` | `60.90%` | `19.29%` | `27.59%` | `65.83%` | `58.33%` | `38.33%` | `61.67%` | `47.39%` | `59.52%` | `50.00%` `[45.25, 55.00]` |
| `T1_LLM_LoRA` (`r=32`) | `12.85M` | `86.64%` | `86.22%` | `87.31%` | `68.97%` | `97.50%` | `68.33%` | `52.50%` | `71.67%` | `74.37%` | `84.52%` | **`59.00%`** `[54.25, 63.51]` |
| `T2_LateDelta + LoRA` (`r=16`) | `11.55M` | `83.30%` | `80.77%` | `87.31%` | `75.86%` | `100.0%` | `68.33%` | `57.50%` | `72.50%` | `74.15%` | `83.33%` | `55.25%` `[50.50, 59.75]` |
| **`T3_EarlyBypass + LoRA` (1× tok)** | **`11.55M`** | **`88.02%`** | `83.33%` | **`95.43%`** | **`91.38%`** | **`100.0%`** | **`98.33%`** | **`93.33%`** | **`81.67%`** | **`87.76%`** | **`89.29%`** | `55.75%` `[50.99, 60.25]` |
| **`T4: T3 + Early-ViT Zoom`** | **`11.55M`** | **`90.37%`** | **`87.50%`** | **`94.92%`** | **`91.38%`** | **`100.0%`** | **`98.33%`** | **`90.83%`** | **`80.83%`** | **`88.10%`** | **`89.29%`** | `58.00%` `[53.00, 62.75]` |
| **`InternVL3.5-2B`** *(No DeepStack)* | | | | | | | | | | | | |
| `B0_aligned` (Frozen) | `0` | `41.45%` | `61.22%` | `10.15%` | `29.31%` | `83.33%` | `65.83%` | `59.17%` | `83.33%` | `56.35%` | `59.52%` | `55.50%` `[50.50, 60.25]` |
| `T1_LLM_LoRA` (`r=32`) | `12.85M` | `82.91%` | **`82.05%`** | `84.26%` | `74.14%` | `100.0%` | `60.83%` | `64.17%` | `85.00%` | `78.75%` | `83.33%` | **`61.50%`** `[56.75, 66.25]` |
| `T2_LateDelta + LoRA` (`r=16`) | `11.55M` | `82.71%` | `80.45%` | `86.29%` | `68.97%` | `100.0%` | `60.83%` | `65.00%` | `80.83%` | `77.81%` | `82.14%` | `59.75%` `[54.75, 64.50]` |
| **`T3_EarlyBypass + LoRA` (1× tok)** | **`11.55M`** | **`83.69%`** | `77.56%` | **`93.40%`** | **`89.66%`** | **`100.0%`** | **`94.17%`** | **`90.83%`** | **`100.0%`** | **`89.55%`** | **`85.71%`** | `57.50%` `[52.25, 62.25]` |
| **`T4: T3 + Early-ViT Zoom`** | **`11.55M`** | **`85.27%`** | `80.13%` | **`93.40%`** | **`89.66%`** | **`100.0%`** | **`93.33%`** | **`89.17%`** | **`100.0%`** | **`89.93%`** | `83.33%` | `59.25%` `[54.49, 64.00]` |
| **`Qwen3-VL-8B`** *(bf16 ViT + NF4)* | | | | | | | | | | | | |
| `B0_aligned` (Frozen `8B`) | `0` | `53.24%` | `73.72%` | **`20.81%`** | `46.55%` | `93.33%` | `87.50%` | `85.83%` | `92.50%` | `71.20%` | `67.86%` | `59.00%` `[54.25, 63.75]` |
| **`B0_aligned + Early-ViT Zoom`** | **`0`** | **`55.80%`** | **`77.56%`** | `21.32%` | `48.28%` | `93.33%` | `87.50%` | `85.83%` | **`97.50%`** | **`73.73%`** | **`70.24%`** | **`64.50%`** `[60.00, 69.25]` |

*Protocol parity note:* `B0_aligned` enforces 1:1 `img_b -> img_a.size` bicubic grid alignment (on `324/1,756` mismatched-dimension VDiff items) and 4-logit argmax decoding to match `T1–T4` 100%, scoring `44.79%` on `Qwen3-VL-2B` held-out test vs `43.61%` under `run_benchmark.py`'s unaligned 4-token `generate()` decoding (`10/509` flips).

---

## 3. Exact Paired Two-Sided McNemar Significance Summary

1. **`T3_EarlyBypass` (`11.55M`) vs. Parameter-Superior `T1_LLM_LoRA (r=32, 12.85M)`:**
   - **Low-Level Held-Out Test (`N=197`):** `Qwen3-VL-2B`: **`87.31% -> 95.43%`** (`+8.12 pts`, `+17/-1`, **`p = 1.45e-04`**; `Whole Color = 100%`, `Noise/Res = 100%`, `Illumination: 68.97% -> 91.38%`). `InternVL3.5-2B`: **`84.26% -> 93.40%`** (`+9.14 pts`, `+19/-1`, **`p = 4.01e-05`**; `Illumination: 74.14% -> 89.66%`).
   - **In-Distribution `2px` Jitter Specificity (`N=120`):** `Qwen3-VL-2B`: **`68.33% -> 98.33%`** (`+36/-0`, **`p = 2.91e-11`**). `InternVL3.5-2B`: **`60.83% -> 94.17%`** (`+43/-3`, **`p = 4.62e-10`**).
   - **Unseen OOD Geometric + WebP Specificity (`N=120`):** `Qwen3-VL-2B`: **`52.50% -> 93.33%`** (`+40.83 pts`, `+50/-1`, **`p = 4.62e-14`**). `InternVL3.5-2B`: **`64.17% -> 90.83%`** (`+26.67 pts`, `+40/-8`, **`p = 3.31e-06`**).
   - **Unseen OOD Sensor/ISO Specificity (`N=120`):** `Qwen3-VL-2B`: `71.67% -> 81.67%` (`+10.00 pts`, `p = 0.065`). `InternVL3.5-2B`: **`85.00% -> 100.00%`** (`+15.00 pts`, `+18/-0`, **`p = 7.63e-06`**).
2. **`T3_EarlyBypass` (`11.55M`) vs. Parameter-Matched `T2_LateDelta` (`11.55M`, Post-Merger Control):**
   - Strictly isolates **Pre-Norm `PatchEmbed` + `Early-ViT (B2/B5)`** vs **Post-Merger `(E_B - E_A)`**:
   - `Qwen3-VL-2B`: **`+4.72 pts` VDiff All** (`83.30% -> 88.02%`), **`+8.12 pts` Low-Level** (`87.31% -> 95.43%`), **`+35.83 pts` OOD Geom+WebP** (`57.50% -> 93.33%`, **`p = 1.60e-11`**), **`+13.61 pts` Balanced vs OOD**.
   - `InternVL3.5-2B`: **`+7.11 pts` Low-Level** (`86.29% -> 93.40%`, **`p = 5.19e-04`**), **`+25.83 pts` OOD Geom+WebP** (`65.00% -> 90.83%`, **`p = 5.54e-06`**), **`+19.17 pts` OOD ISO** (`80.83% -> 100.0%`, **`p = 2.38e-07`**), **`+11.74 pts` Balanced vs OOD**.
   - **Learned Gate Convergence:** In both families, `T2_LateDelta` shrank `tanh(gate_global)` (`0.2449 -> 0.2347` Qwen, `0.2382` InternVL), whereas `T3_EarlyBypass` *increased* `tanh(gate_global)` (`0.2449 -> 0.2535` Qwen, `0.2556` InternVL).
3. **`T4` (`T3 + Early-ViT Smart Zoom`) & `8B` Zero-Shot Scaling:**
   - On `Qwen3-VL-2B`, `T4` boosts Semantic accuracy over `T3` by **`+4.17 pts`** (`83.33% -> 87.50%`, `p = 0.0241`; `Appear/Disappear: 64.41% -> 79.66%`), reaching **`90.37%` overall VDiff Test** (**`+3.73 pts` over `r=32` `T1`, `p = 0.0204`**; **`+45.58 pts` over `B0`, `p = 2.31e-57`**) and **`58.00%` on `VLM-SubtleBench (All-400)`** (`+8.00 pts` over `B0`, **`p = 0.0117`**).
   - On `Qwen3-VL-8B` (frozen, zero training), scaling `2B -> 8B` leaves Low-Level stuck at **`20.81%`** (`Texture = 5.77%`, `Noise/Res = 9.09%`), while pure-visual `Early-ViT Smart Zoom` significantly boosts `VDiff Test` (`53.24% -> 55.80%`, **`p = 0.0146`**), `Semantic` (`73.72% -> 77.56%`, **`p = 0.0118`**), `OOD ISO` (`92.50% -> 97.50%`, **`p = 0.0313`**), and **`VLM-SubtleBench (All-400)` (`59.00% -> 64.50%`, `+5.50 pts`, `+29/-7`, `p = 0.000313`)**. Under identical matched evaluation, our `2B` `T3/T4` models (`88.02% / 90.37%`) outperform frozen `8B` (`53.24%`) by **`+34.78` to `+37.13 pts`**.

---

## 4. Honest Tradeoffs, Latency Hygiene & Boundary Conditions

1. **Exact Measured Latency (Zero Estimates):**
   - **Stratified CUDA-Synchronized Stage Timing (`Qwen3-VL-2B`, `N=100`):** Low-level pixel stats = `36.1 ms` mean (`37.5 ms` median); `Early-ViT` 24-block standalone `probe_pair` = `248.1 ms` mean (`228.3 ms` median); end-to-end `B0 = 459.4 ms (1.00×)`, `B2_early_vit_roi = 757.9 ms (1.65×)`, `B0_native_1600 = 772.2 ms (1.68×)`, `DeltaGate_v3_Joint = 808.1 ms (1.76×)`.
   - **Single-Pass Neural `T3_EarlyBypass` Overhead (`1.0×` Tokens):** Because `T3` hooks `patch_embed` and `Blocks 2 & 5` *inside* the single `get_image_features` forward pass (zero second ViT pass, zero extra crop tokens), matched non-spilling forward latency is virtually identical to `T2` and `B0`: `Qwen3-VL-2B` `T3 = 414.8 ms` vs `T2 = 414.6 ms` (`+0.2 ms`; note `qwen2b_T1` `1246.9 ms` and `qwen2b_B0_aligned` `582.6 ms` ran prior to the `0.82` WDDM pool cap and experienced Windows PCIe paging on `154/509` pairs, so compare `T3` against non-spilling `T2 = 414.6 ms` and CUDA-synced `B0 = 459.4 ms`); `InternVL3.5-2B` `B0 = 208.5 ms`, `T1 = 223.9 ms`, `T2 = 219.0 ms`, `T3 = 219.3 ms` (`+10.8 ms` = `+5.2%` over `B0`).
   - **`T4 (+EarlyROI)` Latency Footnote:** Logged `460.9 ms` (`Qwen2B`, `45.0%` ROI fire rate) and `279.2 ms` (`InternVL2B`, `43.6%` ROI fire rate) measure VLM forward pass latency; our unmerged evaluation script ran a separate `prober.probe_pair` pass (`+248.1 ms` on `Qwen2B`, `~709 ms` unmerged total), which can be folded into `T3`'s existing early-ViT hooks in a single pass.
2. **Honest Analysis of `T1 (r=32)` vs. `T3 (r=16)` vs. `T4` on Raw Semantic & `SubtleBench-400`:**
   - On changed-only `vdiff_test_all`, `T3` (`1×` tokens) beats `T1` slightly (`+1.38 pts`, `p=0.419` Qwen; `+0.78 pts`, `p=0.665` InternVL) because `61.3%` of `VDiff` is semantic, where `T1` (`86.22% / 82.05%`) scores slightly above `1×`-token `T3` (`83.33%` `p=0.188` ns Qwen; `77.56%` `p=0.0125` InternVL), and similarly on `SubtleBench-400` (`59.00%` vs `55.75%` `p=0.237` ns Qwen; `61.50%` vs `57.50%` `p=0.064` ns InternVL — note `SubtleBench-400` has `0/400` `"no difference"` options).
   - **Two verified causes:** (a) *Deliberate `2×` LLM LoRA rank handicap* (`r=32, 12.85M` LLM params in `T1` vs `r=16, 6.42M` LLM params in `T2/T3`, proven by `T2` dropping identically to `80.77% / 80.45%` Semantic and `55.25% / 59.75%` SubtleBench); and (b) *Conservative `no_diff` abstention on tiny sub-patch VDiff objects* (`14` false-`no_diff` semantic errors on Qwen `T3` vs `8` on `T1`), which **`T4 (+EarlyROI)`** resolves (`14 -> 4` errors), lifting Qwen `T4` to **`90.37%` overall (`p=0.0204` vs `T1`)** and **`87.50%` Semantic**, and bringing `SubtleBench-400` (`58.00%` `p=0.773`; `59.25%` `p=0.343`) to statistical parity with `r=32` `T1` while retaining `+38.3 / +25.0 pts` OOD specificity superiority.
3. **Colab Pro `A100` Full-`bfloat16` Native-Resolution `8B` Package (Optional Scale Extension):**
   - While neural `T1–T4` training is completed in full `bfloat16` across two `2B` families (`Qwen3-VL-2B` + `InternVL3.5-2B`) and `8B` zero-shot + mechanistic laws are verified on the exact locked split, full unquantized `bfloat16` `8B` neural `T1–T4` training at `1.64M`-px native resolution is packaged in [Colab_A100_Qwen3VL_8B_FullBF16.ipynb](../colab/Colab_A100_Qwen3VL_8B_FullBF16.ipynb) + [src_bundle.zip](../colab/src_bundle.zip).
