# Stage 1 Proof-Gate Report (`proof_gate_qwen3vl_2b`)

Completed: 2026-12-14 22:24 (+06:00)
Model: `Qwen/Qwen3-VL-2B-Instruct` (`bfloat16`, zero quantization, zero weight training)
Hardware: Local NVIDIA GeForce RTX 3070 (8 GB; measured peak VRAM = `4.38 GiB`; runtime = `27.0 min` for `3,060` VLM evaluations + `510` 25-stage ViT probes)

---

## 1. Stratified Proof-Gate Results (`510` Items Across 4 Suites)

All confidence intervals are **2,000-resample pair-clustered 95% bootstrap CIs** matching `VDiff-Bench` (`arXiv:2609.06245`).

### A. Official `VDiff-Bench` Stratified (`N = 250`, 25 per category across all 10 categories)

| Arm | Overall Acc (%) `[95% CI]` | Semantic (`150`) | Low-Level (`100`) | Picked `"No-Diff"` (%) | True-Neg Spec. (`100`) | 2px-Jitter Neg Spec. (`100`) | Balanced Acc (`Changed + TN`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B_text` (Blind Options Only) | `36.80` `[30.71, 42.97]` | `46.67` | `22.00` | `3.60` | `4.00` | `4.00` | `20.40` |
| `B0` (Official Vanilla 2-Image) | `47.60` `[41.29, 53.97]` | `68.67` | **`16.00`** | `26.40` | `65.00` | `49.00` | `56.30` |
| `B1_pixel_roi` (OpenCV `\|I_A - I_B\|` Crop)* | `33.60` `[27.60, 39.52]` | `52.67` | `5.00` | `55.20` | `92.00` | `83.00` | `62.80` |
| `B2_vit_roi` (Gated ViT-Patch ROI Only) | `48.40` `[42.17, 54.76]` | `70.00` | `16.00` | `25.60` | **`65.00`** | **`49.00`** | `56.70` |
| `B3_lowlevel` (Gated Pre-Invariance Only) | `70.40` `[64.54, 75.90]` | `69.33` | **`72.00`** | `4.80` | **`65.00`** | **`49.00`** | `67.70` |
| **`DeltaGate` (Ours — Dual-Stream)** | **`71.20` `[65.46, 76.89]`** | **`70.67`** | **`72.00`** | **`4.00`** | **`65.00`** (`0%` false triggers) | **`49.00`** (`98%` abstention) | **`68.10` (`+11.80 pts`)** |

*\*Cross-check audit note on `B1_pixel_roi`:* In Stage 1, `B1_pixel_roi` included an extra clause (`"or no difference if identical"`), which inflated its `"no-difference"` pick rate across both changed (`55.2%`) and unchanged (`92.0%`) items. Before launching Stage 2 (`full_vdiff_qwen3vl_2b`), `B1_pixel_roi`'s prompt was unified word-for-word with `B0 / B2 / B3 / DeltaGate` so zero prompt-wording difference confounds Stage 2, and a new causal ablation arm `B3a_patch1to1_only` (1:1 native-pixel patches *without* pre-invariance sensor text) was added.

---

### B. Per-Category Accuracy Breakdown (`N = 25` per category)

| Category | Group | `B_text` | `B0` (Vanilla) | `B2_vit_roi` | `B3_lowlevel` | **`DeltaGate` (Ours)** | Gain vs. `B0` |
|---|---|---:|---:|---:|---:|---:|---:|
| Appear / disappear | Semantic | 44.0 | 56.0 | **64.0** | 56.0 | **64.0** | **+8.0** |
| Change of color (regional) | Semantic | 28.0 | 92.0 | 92.0 | **96.0** | **96.0** | **+4.0** |
| Change of motion | Semantic | 68.0 | 92.0 | 92.0 | 92.0 | **92.0** | 0.0 |
| OCR | Semantic | 44.0 | 68.0 | 68.0 | 68.0 | **68.0** | 0.0 |
| Substitution and size | Semantic | 64.0 | 56.0 | 56.0 | 56.0 | **56.0** | 0.0 |
| Change of position | Semantic | 32.0 | 48.0 | 48.0 | 48.0 | **48.0** | 0.0 |
| **Change of texture** | Low-Level | 12.0 | **0.0** | 0.0 | **76.0** | **76.0** | **+76.0** |
| **Change of noise / resolution** | Low-Level | 8.0 | **12.0** | 12.0 | **64.0** | **64.0** | **+52.0** |
| **Change of color (whole image)** | Low-Level | 48.0 | **16.0** | 16.0 | **64.0** | **64.0** | **+48.0** |
| **Illumination** | Low-Level | 20.0 | **36.0** | 36.0 | **84.0** | **84.0** | **+48.0** |

*(External context from `VDiff-Bench` Table 3: frozen `Qwen3-VL-2B` + `DeltaGate` at **`71.20%`** surpasses `Qwen3-VL-8B` (`58.0%`), `InternVL3.5-8B` (`48.9%`), `LLaVA-OneVision-7B` (`35.8%`), `Grok 4.3` (`67.3%`), and `Gemini 2.5 Flash` (`67.4%`).)*

---

## 2. Mechanistic Discovery (`Q1` — `510`-Pair White-Box 25-Stage ViT Probe)

Saved raw curves: `results/audits/proof_gate_qwen3vl_2b_vit_layer_probe.json`
Saved figure: `results/figures/proof_gate_qwen3vl_2b_vit_layer_survival.png`

1. **The Block-13 Invariance Crossover (Why Low-Level Changes Become Invisible):**
   - In early-to-mid ViT blocks (`B1–B12`), genuine low-level changes (`Texture`, `Whole Color`, `Noise`, `Illumination`) produce **larger** cross-image cosine distance than benign `2px Camera Shift + JPEG q=85` on unchanged images (`0.0532` vs. `0.0353` at `Block 5`, `+50.7%` above nuisance floor).
   - **At `Block 13`, the two curves cross over (`0.0756` vs. `0.0735`).** From `Block 14` through `PatchMerger`, deep semantic invariance compresses genuine low-level differences below the camera-jitter noise floor: at `post_merger` (the tokens fed into the LLM), real low-level changes measure **`0.0634`** — **20.1% weaker than an unchanged image with 2-pixel camera jitter (`0.0794`)**, while semantic changes reach **`0.1495`** (`+88.3%` above jitter).
2. **Spatial Peak-to-Mean Concentration (`Top-5% / Mean`):**
   - Localized semantic edits exhibit sharp spatial concentration across `Blocks 8–16`, separating them cleanly from globally uniform camera jitter and enabling `B2_vit_roi` (`+8.0 pts` on `Appear/Disappear`) with **`0.0%` false triggers** on True-Negative controls.
