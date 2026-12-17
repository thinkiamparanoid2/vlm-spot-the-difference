"""Crash-safe sequential GPU orchestrator for the complete Defense Diagnostic & Neural Bypass Suite.

Runs each experiment in an isolated subprocess so CUDA memory is 100% freed between models,
automatically skipping any completed stage whose summary JSON already exists.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402


def run_stage(label: str, out_json: Path, cmd: list[str]) -> None:
    if out_json.exists():
        print(f"\n[SKIP - ALREADY DONE] {label} -> {out_json.name}", flush=True)
        return
    print(f"\n{'=' * 78}\n[START] {label}\n[CMD]   {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    dt = (time.time() - t0) / 60.0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {proc.returncode} after {dt:.1f}m")
    print(f"[DONE] {label} finished cleanly in {dt:.1f} min -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-8b-local", action="store_true", help="Also run Qwen3-VL-8B QLoRA locally if VRAM permits")
    args = ap.parse_args()

    py = sys.executable
    src_dir = Path(__file__).resolve().parent
    qwen2b = str(env_config.MODELS_DIR / "Qwen3-VL-2B-Instruct")
    ivl2b = str(env_config.MODELS_DIR / "InternVL3_5-2B-HF")
    qwen8b = str(env_config.MODELS_DIR / "Qwen3-VL-8B-Instruct")
    aud = env_config.AUDITS_DIR

    stages: list[tuple[str, Path, list[str]]] = [
        # 1. All 5 Red-Team Diagnostics + Stratified Linear Decodability Probes + Native-1600px + OOD
        (
            "Stage 1: Defense Diagnostics, Timing, Stratified Linear Probes, Native-1600px & OOD (Qwen3-VL-2B)",
            aud / "defense_diag_v2_qwen3vl_2b_audit.json",
            [py, "-u", str(src_dir / "run_defense_diagnostics.py"), "--run-name", "defense_diag_v2_qwen3vl_2b"],
        ),
        # 2. Qwen3-VL-2B Controlled Neural Architecture Ablation Ladder (B0 -> T1 r=24 -> T2 Late -> T3 Early + T4 ROI)
        (
            "Stage 2A: Qwen3-VL-2B Matched Frozen B0 Baseline",
            aud / "qwen2b_B0_aligned_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "qwen2b_B0_aligned",
                "--family", "qwen3vl",
                "--model-dir", qwen2b,
                "--arch", "frozen_b0",
            ],
        ),
        (
            "Stage 2B: Qwen3-VL-2B T1 Standard LLM-LoRA (Parameter-Superior r=32, alpha=64)",
            aud / "qwen2b_T1_LLM_LoRA_r32_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "qwen2b_T1_LLM_LoRA_r32",
                "--family", "qwen3vl",
                "--model-dir", qwen2b,
                "--arch", "lora_only",
                "--lora-r", "32",
                "--lora-alpha", "64",
                "--epochs", "3",
            ],
        ),
        (
            "Stage 2C: Qwen3-VL-2B T2 Post-Merger Late-Delta + LoRA (r=16)",
            aud / "qwen2b_T2_LateDelta_LoRA_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "qwen2b_T2_LateDelta_LoRA",
                "--family", "qwen3vl",
                "--model-dir", qwen2b,
                "--arch", "late_delta",
                "--lora-r", "16",
                "--lora-alpha", "32",
                "--d-hid", "384",
                "--epochs", "3",
            ],
        ),
        (
            "Stage 2D: Qwen3-VL-2B T3 Pre-Norm + Early-ViT Residual Bypass + LoRA (r=16) & T4 (+EarlyROI)",
            aud / "qwen2b_T3_EarlyBypass_LoRA_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "qwen2b_T3_EarlyBypass_LoRA",
                "--family", "qwen3vl",
                "--model-dir", qwen2b,
                "--arch", "early_bypass",
                "--lora-r", "16",
                "--lora-alpha", "32",
                "--d-hid", "384",
                "--epochs", "3",
                "--eval-plus-roi",
            ],
        ),
        # 3. InternVL3.5-2B Cross-Architecture Neural Replication Ladder
        (
            "Stage 3A: InternVL3.5-2B Matched Frozen B0 Baseline",
            aud / "internvl2b_B0_aligned_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "internvl2b_B0_aligned",
                "--family", "internvl",
                "--model-dir", ivl2b,
                "--arch", "frozen_b0",
            ],
        ),
        (
            "Stage 3B: InternVL3.5-2B T1 Standard LLM-LoRA (Parameter-Superior r=32, alpha=64)",
            aud / "internvl2b_T1_LLM_LoRA_r32_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "internvl2b_T1_LLM_LoRA_r32",
                "--family", "internvl",
                "--model-dir", ivl2b,
                "--arch", "lora_only",
                "--lora-r", "32",
                "--lora-alpha", "64",
                "--epochs", "3",
            ],
        ),
        (
            "Stage 3C: InternVL3.5-2B T2 Post-Projector Late-Delta + LoRA (r=16)",
            aud / "internvl2b_T2_LateDelta_LoRA_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "internvl2b_T2_LateDelta_LoRA",
                "--family", "internvl",
                "--model-dir", ivl2b,
                "--arch", "late_delta",
                "--lora-r", "16",
                "--lora-alpha", "32",
                "--d-hid", "384",
                "--epochs", "3",
            ],
        ),
        (
            "Stage 3D: InternVL3.5-2B T3 Pre-Norm + Early-ViT Residual Bypass + LoRA (r=16) & T4 (+EarlyROI)",
            aud / "internvl2b_T3_EarlyBypass_LoRA_summary.json",
            [
                py, "-u", str(src_dir / "train_neural_bypass.py"),
                "--exp-name", "internvl2b_T3_EarlyBypass_LoRA",
                "--family", "internvl",
                "--model-dir", ivl2b,
                "--arch", "early_bypass",
                "--lora-r", "16",
                "--lora-alpha", "32",
                "--d-hid", "384",
                "--epochs", "3",
                "--eval-plus-roi",
            ],
        ),
    ]

    if args.include_8b_local:
        stages.extend(
            [
                (
                    "Stage 4A: Qwen3-VL-8B Matched Frozen B0 Baseline (bf16 ViT + NF4 LLM)",
                    aud / "qwen8b_B0_aligned_summary.json",
                    [
                        py, "-u", str(src_dir / "train_neural_bypass.py"),
                        "--exp-name", "qwen8b_B0_aligned",
                        "--family", "qwen3vl",
                        "--model-dir", qwen8b,
                        "--arch", "frozen_b0",
                        "--load-in-4bit",
                    ],
                ),
                (
                    "Stage 4B: Qwen3-VL-8B T1 Standard QLoRA (r=24)",
                    aud / "qwen8b_T1_LLM_LoRA_r24_summary.json",
                    [
                        py, "-u", str(src_dir / "train_neural_bypass.py"),
                        "--exp-name", "qwen8b_T1_LLM_LoRA_r24",
                        "--family", "qwen3vl",
                        "--model-dir", qwen8b,
                        "--arch", "lora_only",
                        "--lora-r", "24",
                        "--lora-alpha", "48",
                        "--epochs", "2",
                        "--load-in-4bit",
                    ],
                ),
                (
                    "Stage 4C: Qwen3-VL-8B T3 EarlyBypass + QLoRA (r=16) & T4 (+EarlyROI)",
                    aud / "qwen8b_T3_EarlyBypass_LoRA_summary.json",
                    [
                        py, "-u", str(src_dir / "train_neural_bypass.py"),
                        "--exp-name", "qwen8b_T3_EarlyBypass_LoRA",
                        "--family", "qwen3vl",
                        "--model-dir", qwen8b,
                        "--arch", "early_bypass",
                        "--lora-r", "16",
                        "--lora-alpha", "32",
                        "--d-hid", "384",
                        "--epochs", "2",
                        "--load-in-4bit",
                        "--eval-plus-roi",
                    ],
                ),
            ]
        )

    stages.append(
        (
            "Stage 5: Paired Exact McNemar & Bootstrap Statistical Audit Across All Trained Models",
            aud / "neural_bypass_mcnemar_audit.json",
            [py, "-u", str(src_dir / "compute_neural_stats.py")],
        )
    )

    t_all = time.time()
    for label, out_json, cmd in stages:
        run_stage(label, out_json, cmd)
    print(f"\n[ALL STAGES COMPLETE] Total pipeline runtime: {(time.time() - t_all)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
