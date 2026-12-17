# `vlm-spot-the-difference`: Diagnosing & Rescuing Two-Image Comparison Blindness in VLMs via Pre-Norm + Early-ViT Neural Residual Bypass

White-box mechanistic diagnosis, stratified linear decodability audits, and an end-to-end neural cross-image residual bypass (`EarlyPreNormBypassAdapter`, `T3 / T4`) for two-image fine-grained comparison in Vision-Language Models (`Qwen3-VL-2B`, `InternVL3.5-2B`, and `Qwen3-VL-8B`).

Backed by **`11/11` automated unit & anti-leakage tests**, a **perceptual + SHA-1 scene-disjoint split** (`min cross-split 16×16 RGB MAE >= 9.03/255`; `train = 981`, `val = 266`, `test = 509`), and **`25,173` independently audited raw evaluation records** (`0` duplicates, `0` missing rows, `171` paired two-sided McNemar tests).

> **Quick Read for Reviewers / Advisors:** Start with the 3-page plain-English PDF brief: [**`docs/RA_Research_Brief_SpotTheDifference_VLMs.pdf`**](docs/RA_Research_Brief_SpotTheDifference_VLMs.pdf) and the full audited ledger [**`docs/MASTER_RESULTS.md`**](docs/MASTER_RESULTS.md).

---

## 1. Mechanistic Discovery: Why Frozen VLMs Fail & Why Post-Merger LoRA Breaks Under Camera Shake

![Cross-Architecture Vision-Encoder Probing](results/figures/fig1_cross_arch_mechanistic.png)

1. **Localized Semantic Edits Peak in Early-ViT (`Blocks 1–6`):** Across `Qwen3-VL-2B` (24 blocks + DeepStack), `Qwen3-VL-8B` (27 blocks + DeepStack), and `InternVL3.5-2B` (`InternViT-300M`, **no DeepStack**), spatial patch concentration (`Top-5% / Mean` token-centered cosine distance) isolates localized semantic edits in **Early-ViT `B1–B6`** (`AUC = 0.893` `Qwen3-VL-2B`, `0.765` `Qwen3-VL-8B`, `0.773` `InternViT-300M`) before mid-depth self-attention smears spatial locality. Uncapping resolution to native `1.64M` px confirms `B2_early_vit_roi_native_1600` (`49.31%`) still adds `+5.77 pts` Semantic over `B0_native_1600` (`45.58%`).
2. **Cross-Image LLM Readout Bottleneck + Post-Merger SNR Collapse:** Stratified 4-stage L2 linear probes (`Qwen3-VL-2B`) prove `Post-Merger` tokens still retain **`86.29%`** 4-way low-level attribute directionality (`vs 91.88%` at `PatchEmbed` / `Block 3`), yet frozen VLMs score **`10.15%–20.81%`** (even at `8B`) because causal LLM attention fails to subtract distant token blocks. Crucially, **`Changed vs. Unseen Symmetric OOD Camera-Shake` linear `ROC-AUC` drops from `0.7496` (`Block 3` peak) to `0.6391` (`Post-Merger`)**. Standard post-merger LoRA (`T1 / T2`) therefore recovers clean recall only by pushing its decision boundary into the noise floor — suffering **`32%–48%` false alarms** under benign unseen camera shake + WebP compression.

---

## 2. Main Neural Ablation Results (`0` OpenCV, `0` Text Hints)

![Neural Ablation Ladder Across VLM Families and Scales](results/figures/fig4_neural_ablation_ladder.png)

*Locked perceptual scene-disjoint held-out test (`N = 509`: `312` Semantic, `197` Low-Level), `N = 120` per symmetric negative/OOD control suite, and external zero-shot `VLM-SubtleBench (All-400)`. `BalOOD = 0.5 × (VDiff Test + Mean Unseen OOD Neg Spec)`.*

| Backbone & Method | Trainable Params | VDiff Test (`509`) | Sem (`312`) | Low (`197`) | 2px-Jit Spec | Unseen OOD Geom | Unseen OOD ISO | **BalOOD** | Subtle-400 (`0`-shot) | Latency (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-VL-2B` (`B0_aligned`)** | `0` | `44.79%` | `60.90%` | `19.29%` | `58.33%` | `38.33%` | `61.67%` | `47.39%` | `50.00%` | `413.4` |
| `T1_LLM_LoRA (r=32)` | `12.85M` | `86.64%` | `86.22%` | `87.31%` | `68.33%` | `52.50%` | `71.67%` | `74.37%` | `59.00%` | `506.9` |
| `T2_LateDelta + LoRA (r=16)` | `11.55M` | `83.30%` | `80.77%` | `87.31%` | `68.33%` | `57.50%` | `72.50%` | `74.15%` | `55.25%` | `414.6` |
| **`T3_EarlyBypass + LoRA` (Ours, `1×` tok)** | **`11.55M`** | **`88.02%`** | `83.33%` | **`95.43%`** | **`98.33%`** | **`93.33%`** | **`81.67%`** | **`87.76%`** | `55.75%` | **`414.8`** |
| **`T4: T3 + Early-ViT Zoom` (Ours)** | **`11.55M`** | **`90.37%`** | **`87.50%`** | **`94.92%`** | `96.67%` | `90.83%` | `80.83%` | **`88.10%`** | **`58.00%`** | `668.7` |
| **`InternVL3.5-2B` (`B0_aligned`, no DeepStack)** | `0` | `41.45%` | `61.22%` | `10.15%` | `65.83%` | `59.17%` | `83.33%` | `56.35%` | `55.50%` | `208.5` |
| `T1_LLM_LoRA (r=32)` | `12.85M` | `82.91%` | `82.05%` | `84.26%` | `60.83%` | `64.17%` | `85.00%` | `78.75%` | `61.50%` | `269.4` |
| `T2_LateDelta + LoRA (r=16)` | `11.55M` | `82.71%` | `80.45%` | `86.29%` | `60.83%` | `65.00%` | `80.83%` | `77.81%` | `59.75%` | `219.0` |
| **`T3_EarlyBypass + LoRA` (Ours, `1×` tok)** | **`11.55M`** | **`83.69%`** | `77.56%` | **`93.40%`** | **`94.17%`** | **`90.83%`** | **`100.0%`** | **`89.55%`** | `57.50%` | **`219.3`** |
| **`T4: T3 + Early-ViT Zoom` (Ours)** | **`11.55M`** | **`85.27%`** | `80.13%` | **`93.40%`** | `93.33%` | `89.17%` | **`100.0%`** | **`89.93%`** | `59.25%` | `341.0` |
| **`Qwen3-VL-8B` (`B0_aligned`, `4×` scale)** | `0` | `53.24%` | `73.72%` | `20.81%` | `87.50%` | `85.83%` | `92.50%` | `71.20%` | `59.00%` | `932.3` |
| **`Qwen3-VL-8B + Early-ViT Zoom` (`0` train)** | `0` | **`55.80%`** | **`77.56%`** | `21.32%` | `87.50%` | `85.83%` | **`97.50%`** | **`73.73%`** | **`64.50%`** | `1036.2` |

### Key Verified Takeaways ([`results/audits/neural_bypass_mcnemar_audit.json`](results/audits/neural_bypass_mcnemar_audit.json))
- **Beats higher-parameter `T1 (r=32)` and parameter-matched `T2_LateDelta` on both VLM families:** With `1.30M` *fewer* trainable parameters than `T1` and `<1 ms` overhead over `T2`, single-pass **`T3_EarlyBypass`** lifts Low-Level to **`95.43%`** (`p = 1.45e-04`, Qwen2B) and **`93.40%`** (`p = 4.01e-05`, InternVL2B), and lifts Unseen `Geom+WebP` OOD specificity **`52.50% → 93.33%`** (`p = 4.62e-14`, Qwen2B) and **`64.17% → 90.83%`** (`p = 3.31e-06`, InternVL2B; **`100.0%`** OOD ISO, `p = 7.63e-06`).
- **`T4` (`T3 + Early-ViT Zoom`)** achieves **`90.37%`** VDiff Test on `Qwen3-VL-2B` (`p = 0.0204` vs `T1`, `p = 2.31e-57` vs `B0`) and **`58.00%`** zero-shot on external `VLM-SubtleBench (All-400)` (`p = 0.0117` vs `B0`).
- **Scale doesn't cure low-level blindness (`Qwen3-VL-8B`):** Frozen `8B` stays blind on Low-Level (`20.81%`) and trails our `2B` `T3/T4` by `34.8–37.1 pts` overall, while pure-visual `Early-ViT Smart Zoom` lifts `8B` on **`VLM-SubtleBench (All-400)` from `59.00% → 64.50%`** (`+29/-7`, `p = 0.000313`).

---

## 3. Additional Visual Evidence

| Training-Free Specificity-Accuracy Pareto Audit | Qualitative Localization & Failure Cases |
| :---: | :---: |
| ![Pareto Specificity Tradeoff](results/figures/fig2_pareto_specificity_tradeoff.png) | ![Qualitative Examples](results/figures/fig3_qualitative_examples.png) |

---

## 4. Repository Layout

```text
vlm-spot-the-difference/
├── docs/
│   ├── RA_Research_Brief_SpotTheDifference_VLMs.pdf   # 3-page verified plain-English brief
│   ├── RA_Research_Brief_SpotTheDifference_VLMs.tex   # Clean LaTeX source (0 warnings)
│   ├── MASTER_RESULTS.md                              # Complete audited tables, McNemar stats & tradeoffs
│   ├── EXPERIMENTAL_PROTOCOL.md                       # Locked protocol & evaluation rubric
│   ├── LITERATURE_VERIFIED.md                         # Verified arXiv baselines & literature positioning
│   └── MISTAKES_AND_GUARDRAILS.md                     # Logged pre-training / audit failure modes & fixes
├── src/
│   ├── splits_and_ood.py                              # SHA-1 + 16×16 RGB perceptual clustering & symmetric OOD generators
│   ├── neural_bypass.py                               # FP32-master LoRA, LateDelta, and EarlyPreNormBypassAdapter (Qwen3-VL & InternVL3.5)
│   ├── train_neural_bypass.py                         # Crash-safe trainer & locked-split evaluator (2B/8B)
│   ├── run_defense_diagnostics.py                     # 4-stage linear probes, B_sensor_text_only, 1.64M-px native res, CUDA timing
│   ├── run_full_defense_pipeline.py                   # End-to-end sequential reproduction runner
│   ├── vit_probing.py & internvl_adapter.py           # Cross-architecture ViT hooks & Early-ViT B1–B6 ROI localization
│   ├── compute_neural_stats.py & make_neural_figures.py # Exact paired McNemar tests & publication plots
│   └── download_all.py & download_subtlebench.py      # Dataset & model download helpers
├── data/splits/
│   └── vdiff_scene_disjoint_split.json                # Locked perceptual scene-disjoint split (train/val/test IDs)
├── results/
│   ├── audits/                                        # 32 summary, linear-probe & paired McNemar JSON audits
│   ├── figures/                                       # All 13 publication & per-model layer-survival figures
│   └── runs/                                          # Raw per-item JSONL predictions (25,173+ audited records)
├── colab/
│   ├── Colab_A100_Qwen3VL_8B_FullBF16.ipynb           # Optional 1-click Colab Pro A100 full-bfloat16 8B trainer
│   ├── run_colab_8b_neural_and_native.py              # Full-bf16 8B neural training & native-res runner
│   └── src_bundle.zip                                 # Self-contained source + locked split bundle for Colab
├── tests/
│   ├── test_neural_bypass.py                          # Adapter invariance, FP32 master weight, & split non-leakage tests
│   └── test_pipeline.py                               # Prompt/parser, choice extraction & signal guardrail tests
└── requirements.txt
```

---

## 5. Reproducibility

```bash
# 1. Install dependencies (install CUDA PyTorch first)
pip install -r requirements.txt

# 2. Verify all 11 unit & anti-leakage tests (CPU, ~8s)
CUDA_VISIBLE_DEVICES="" pytest tests -v

# 3. Recompute exact paired McNemar statistics & figures directly from checked-in raw JSONLs (CPU, ~5s)
python src/compute_neural_stats.py
python src/make_neural_figures.py

# 4. (Optional GPU) Download VDiff-Bench + VLM-SubtleBench and run full 2-family diagnostic + neural pipeline
python src/download_all.py
python src/download_subtlebench.py
python -u src/run_full_defense_pipeline.py
```

Set `VLM_DIFF_ROOT=/path/to/vlm-spot-the-difference` if running from a custom mount point (defaults cleanly to the repo root via `src/env_config.py`).
