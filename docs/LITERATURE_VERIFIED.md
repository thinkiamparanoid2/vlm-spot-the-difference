# Verified Primary Literature & Baseline Numbers (`vlm-spot-the-difference`)

All titles, author lists, arXiv IDs, URLs, and empirical figures below were verified directly against `https://arxiv.org/abs/<id>` and `https://arxiv.org/html/<id>` on 2026-12-14. Zero secondary-summary paraphrases.

---

## 1. Core Benchmarks

### [1] VDiff-Bench (`arXiv:2609.06245v1`, Sept 2026)
- **Exact Title:** *VDiff-Bench: A Challenging Benchmark for Fine-Grained Image Difference Identification*
- **Authors:** Yixin Wan, Tianle Zheng, Kai-Wei Chang (UCLA)
- **Official Dataset (Verified `HTTP 200`, CC0 / Ungated):** https://huggingface.co/datasets/elaine1wan/image_diff_data
- **Scale & Taxonomy:** 1,756 4-way MCQs over 1,543 distinct image pairs across 10 categories:
  - *Semantic Group (6 categories, 1,087 questions):* Change of position (158), Change of motion (138), Change of color — regional (170), Appear / disappear (201), Substitution and size (199), OCR (221).
  - *Low-Level Visual Group (4 categories, 669 questions):* Change of color — whole image (147), Change of noise / resolution (150), Change of texture (177), Illumination (195).
- **Official Evaluation Prompt (Appendix B, `temperature = 0`, images supplied in `A-B` order):**
  ```text
  You are given image A and image B. Choose the option that correctly describes a real difference between image A and image B.
  Options:
  A. [option A]
  B. [option B]
  C. [option C]
  D. [option D]
  Answer ONLY one of the choice labels (e.g. 'A.') without other text:
  ```
- **Published Baseline Accuracy — Table 3 (%):**

| Model | Pos | Motion | Reg.Col | Whole.Col | App/Dis | Noise | Texture | Subst/Size | OCR | Illum | **Overall** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-8B` (thinking off) | 59.5 | 87.7 | 86.5 | **21.8** | 53.2 | **45.3** | **8.5** | 71.4 | 83.3 | 55.4 | **58.0** |
| `InternVL3.5-8B` | 56.3 | 84.8 | 85.3 | **6.1** | 52.7 | **3.3** | **3.4** | 73.9 | 66.5 | 44.6 | **48.9** |
| `LLaVA-OneVision-Qwen2-7B` | 43.7 | 74.6 | 73.5 | **1.4** | 32.8 | **7.3** | **5.1** | 46.2 | 52.5 | 18.5 | **35.8** |
| `Grok 4.3` (Proprietary) | 75.9 | 96.4 | 89.4 | 87.1 | 68.7 | **5.3** | **15.3** | 83.9 | 90.0 | 55.9 | **67.3** |
| `GPT-5.4` (Proprietary) | — | — | — | — | — | — | — | — | 86.0 | — | **86.2** (pair macro) |
| `Gemini 3.1 Pro` (Proprietary) | 88.6 | 91.3 | 94.7 | 86.4 | 75.1 | 100.0 | 87.6 | 94.5 | 92.8 | 87.2 | **89.6** |

- **Published `"No-Difference"` False-Negative Selection Rates — Table 6 (%):**
  - `Qwen3-VL-8B` (thinking off): Whole color `74.8%`, Noise `22.0%`, Texture `74.0%`, Illum `35.4%`, Overall `24.8%`.
  - `InternVL3.5-8B`: Whole color `93.2%`, Noise `87.3%`, Texture `90.4%`, Illum `42.1%`, Overall `36.8%`.
  - `LLaVA-OneVision-Qwen2-7B`: Whole color `93.9%`, Noise `88.7%`, Texture `72.3%`, Illum `72.8%`, Overall `43.1%`.
- **Critical Structural Note:** Every question in `VDiff-Bench` has a real change (`"no difference"` is 100% a distractor; random guess = `25.0%`, informed non-no-diff guess = `33.3%`). Therefore, we pair `VDiff-Bench` with a **True-Negative Unchanged Control Set** (`I_A == I_A` and benign shift controls) so false-alarm rates are strictly measured.

---

### [2] VLM-SubtleBench (`arXiv:2603.07888v1`, March 2026 / ICLR)
- **Exact Title:** *VLM-SubtleBench: How Far Are VLMs from Human-Level Subtle Comparative Reasoning?*
- **Authors:** Minkyu Kim, Sangheon Lee, Dongmin Park
- **Official Dataset & Repo (Verified `HTTP 200`):**
  - https://huggingface.co/datasets/KRAFTON/VLM-SubtleBench
  - https://github.com/krafton-ai/VLM-SubtleBench
- **Scope:** 10 subtle difference types (*Attribute, State, Emotion, Temporal, Spatial, Existence, Quantity, Quality, Viewpoint, Action*) across natural, industrial, aerial, and medical domains.
- **Key Baseline Findings:** Horizontal side-by-side image concatenation degrades subtle comparison accuracy; naive pixel-subtraction ROI boxes help clean synthetic spatial pairs but degrade under real lighting/camera jitter.

---

### [3] M3-Verse (`arXiv:2512.18735`, Dec 2025)
- **Exact Title:** *$M^3$-Verse: A "Spot the Difference" Challenge for Large Multimodal Models*
- **Authors:** Kewei Wei, Bocheng Hu, Jie Cao, Xiaohan Chen, Zhengxi Lu et al.
- **Scope:** 270 indoor scenes, 2,932 questions probing before/after multi-view object state transitions.

---

## 2. Closest Methodological Competitors (Anti-Scoop Matrix)

| Paper | Exact Mechanism | Requires Training? | Where It Stops Short (Our Differentiation) |
|---|---|---|---|
| **Stateful Visual Encoders** — Wang, Yu, Yala, Chan, Gonzalez, Darrell (`arXiv:2606.04433`, June 2026, UC Berkeley) | Modifies the ViT encoder architecture to condition `Image B` features on `Image A` features during encoding, then runs supervised fine-tuning. | **Yes** (ViT architectural modification + multi-image SFT) | Proves *why* stateless ViT encoders attenuate non-semantic changes before the LLM sees them, **but requires retraining the visual backbone** rather than rescuing frozen off-the-shelf VLMs at inference time. |
| **Seen but Unsaid** — Zhaoning Zhang (`arXiv:2611.21539`, Nov 2026; **no public code released**) | Probes `Qwen3-VL-2B/4B/8B/32B`, `InternVL3.5-8B`, `Gemma-3-12B`; shows cross-image correspondence runs through 16–32 LLM attention heads (`0.02%` params) and fine-tunes those heads (+25–28 pts on `SPair-71k`). | **Yes** (supervised head fine-tuning on correspondence labels) | Only studies **point/shape matching** (`SPair-71k`, `HPatches`) where objects are already salient in ViT tokens. Does **not** address subtle/low-level differences lost upstream in stateless ViT compression (`Texture 8.5%`, `Whole Color 21.8%` on `Qwen3-VL-8B`), nor true-negative unchanged specificity. |
| **C2FT** — He, Cui, Qiu, Zhai et al. (`arXiv:2611.41501`, Nov 2026) | *Confuse-then-Contrast Fine-Tuning*: mines uncertain hard-negative multi-image groups for joint SFT (+3.87% over SFT on `Qwen3-VL-4B` FGVC/VQA). | **Yes** (full/LoRA multi-image SFT) | Training-time curriculum for single-image FGVC/VQA discrimination; does not solve inference-time paired spot-the-difference or low-level signal attenuation. |
| **MLLMs Know Where to Look** — Zhang et al. (`arXiv:2502.17422`, ICLR 2025) | Training-free single-image attention cropping to zoom into small details on single-image VQA. | **No** (training-free) | Single-image VQA only; relies on text-to-image LLM attention (which fails when cross-image change was attenuated upstream or is distributed globally like noise/texture/color). |
