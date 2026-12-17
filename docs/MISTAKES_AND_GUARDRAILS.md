# Research Guardrails & Cross-Check Rules (`vlm-spot-the-difference`)

Created: 2026-12-14

Every script, dataset count, baseline number, and paper citation in this repository must pass the 6 checks below before being logged or claimed.

## 1. Storage & Hardware Guardrails (`F:\` Only)
- **Zero `C:` pollution:** `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME`, `PIP_CACHE_DIR`, and `TMPDIR` are pinned inside `F:\vlm-spot-the-difference\.cache\`.
- **Zero redundant copies:** `.venv` links `torch 2.14.1+cu126` from `F:\Thesis-post\.venv` via `shared_base.pth` (saving ~3.8 GB), and `VDiff-Bench` parquet shards are streamed directly via `pyarrow.parquet` without duplicating an uncompressed Hugging Face Arrow cache (saving ~6 GB).
- **VRAM budget (Local RTX 3070, 8192 MiB total / ~6380 MiB free under desktop load):** Primary local mechanistic & benchmark model is `Qwen/Qwen3-VL-2B-Instruct` in native `bfloat16` (~4.07 GB weights, zero quantization distortion). Larger `8B` validation runs target Colab Pro `L4 (22.5 GB)` / `A100`.

## 2. Anti-Shortcut & `"No Difference"` Bias Rule (Critical!)
- **Known benchmark trap:** In `VDiff-Bench` (`arXiv:2609.06245`), all 1,756 image pairs contain an actual change; the 4th option (`"no difference"` / `"There is no difference..."`) is a **100% distractor** across the dataset.
- **Why naive methods cheat:** Any heuristic or prompt that merely discourages selecting `"no difference"` will artificially inflate `VDiff-Bench` accuracy without improving visual perception.
- **Mandatory control:** Every method evaluated on `VDiff-Bench` MUST simultaneously be evaluated on a **True-Negative Control Set** (`data/negative_controls/`):
  1. **Exact Identical Pairs (`I_1 == I_1`):** Must predict `"no difference"` (measures pure hallucination false-alarm rate).
  2. **Benign Nuisance Pairs (tiny global brightness/JPEG compression jitter without semantic or localized structural change, vs. true localized change):** Separates genuine difference perception from brittle raw pixel subtraction (`|I_1 - I_2|`).
- **Required reporting:** Always report **(a) Overall & Per-Category Accuracy on Changed Pairs**, **(b) `"No-Difference"` Selection Rate on Changed Pairs**, and **(c) Specificity / False-Alarm Rate on Unchanged Control Pairs**, plus **Balanced Accuracy = 0.5 * (Changed Recall + Unchanged Specificity)**.

## 3. Baseline Reproduce-Before-Innovating Rule
- Before claiming any improvement from our method, reproduce `B0` (vanilla 2-image `Qwen3-VL-2B-Instruct` using `VDiff-Bench`'s official evaluation prompt) and cross-check category trends (Semantic vs. Low-Level categories) against `arXiv:2609.06245`.
- Compare against strong simple baselines first:
  - `B0`: Standard 2-image VLM inference.
  - `B1`: Raw pixel-difference (`|I_1 - I_2|`) bounding-box crop zoom (the pixel-subtraction baseline tested in `VLM-SubtleBench`, `arXiv:2603.07888` — test both aligned pairs and slight spatial/illumination jitter to expose where pixel subtraction breaks).
  - `B2`: Text-only Chain-of-Thought comparative prompting (describe each image / compare step-by-step before choosing).

## 4. Crash-Safe 24/7 Execution
- Every evaluation run writes **one JSON line per completed sample (`flush=True`)** to `results/runs/<run_name>.jsonl`.
- Re-running any command automatically skips already-completed `sample_id`s, making 24/7 unattended runs immune to power blips, Windows updates, or manual restarts.

## 5. Direct Primary Source Verification
- Never quote a paper title, author list, or percentage from secondary search summaries. Fetch `https://arxiv.org/abs/<id>` or `https://arxiv.org/html/<id>` directly.
- Never write rounded/illustrative percentages without an explicit source script or primary table citation.

## 6. Post-Red-Team Experimental & Defense Guardrails (Added 2026-12-16)
- **Explicit Stage Timing:** Time `probe_pair()`, `extract_low_level_signals()`, and VLM `generate()` separately; never report estimated `"~"` latencies.
- **Native-Resolution Control & Internal Baseline Parity:** Never compare `576*32*32`-capped or 4-bit NF4 runs against external full-precision leaderboards. Validate `B2_early_vit_roi` against uncapped native-resolution `B0`.
- **Pair-Disjoint Dev/Test Discipline:** Keep `pair_hash`-disjoint dev/test splits when tuning routing rules, or explicitly separate pre-registered `v1` from post-hoc `v3_Joint`. Keep `All-400` primary on `VLM-SubtleBench`.
- **Zero-Image Sensor Ablation (`B_sensor_text_only`):** Quantify how much MCQ accuracy `ll_note` achieves with **zero images** so pure-visual VLM gains (`B2_early_vit_roi`, `B3b_visual_diff_card`) are cleanly separated from classical OpenCV text hints.
- **OOD Negative Controls & Linear Probe:** Evaluate `SymGate` on perturbation families unseen during calibration (rotation/scale/WebP/exposure), and test pre- vs post-`PatchMerger` linear decodability before saying `"erased"` vs `"attenuated"`.
