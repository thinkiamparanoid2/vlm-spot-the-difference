"""Turnkey Colab Pro A100 (40GB/80GB) Full-Precision (`bfloat16`) Uncapped-Resolution `Qwen3-VL-8B` Suite.

Eliminates 4-bit quantization and 576*32*32 resolution-cap confounds completely by running
unquantized `bfloat16` `Qwen3-VL-8B-Instruct` at native `1600*32*32` (~1.64M px) resolution across
the locked perceptual scene-disjoint split (`v2_perceptual_scene_disjoint`), symmetric OOD controls,
and `VLM-SubtleBench (All-400)`:
  1. `qwen8b_bf16_native_B0` (unquantized native-resolution baseline)
  2. `qwen8b_bf16_native_T1_LLM_LoRA_r24` (parameter-superior LoRA baseline)
  3. `qwen8b_bf16_native_T2_LateDelta_LoRA` (post-merger cross-image delta control)
  4. `qwen8b_bf16_native_T3_EarlyBypass_LoRA` (+ `T4_Plus_EarlyROI`)

Usage inside Google Colab (A100 runtime):
    !pip install -q "transformers>=5.0" accelerate huggingface_hub pyarrow qwen-vl-utils scipy scikit-learn
    !python colab/run_colab_8b_neural_and_native.py --drive-root /content/drive/MyDrive/vlm-spot-the-difference
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-root", type=str, required=True)
    ap.add_argument("--repo-root", type=str, default=".")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--max-pixels", type=int, default=1600 * 32 * 32)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    drive_root = Path(args.drive_root).resolve()
    repo_root = Path(args.repo_root).resolve()
    src_dir = repo_root / "src"
    local_root = Path("/content/vlm_a100_work")
    data_dir = local_root / "data"
    vdiff_dir = data_dir / "vdiff_bench"
    models_dir = local_root / "models"

    for p in (vdiff_dir, models_dir, drive_root / "runs", drive_root / "audits", drive_root / "checkpoints"):
        p.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["VLM_DIFF_ROOT"] = str(local_root)
    env["HF_HOME"] = str(local_root / ".cache" / "hf")
    env["HF_HUB_CACHE"] = str(local_root / ".cache" / "hf" / "hub")

    from huggingface_hub import hf_hub_download, snapshot_download

    model_local = models_dir / "Qwen3-VL-8B-Instruct"
    print(f"[A100] Snapshot-downloading {args.model_id} -> {model_local}...", flush=True)
    snapshot_download(repo_id=args.model_id, local_dir=str(model_local), max_workers=8)

    print("[A100] Downloading VDiff-Bench 9 Parquet shards...", flush=True)
    for idx in range(9):
        hf_hub_download(
            repo_id="elaine1wan/image_diff_data",
            repo_type="dataset",
            filename=f"data/train-{idx:05d}-of-00009.parquet",
            local_dir=str(vdiff_dir),
        )

    # Symlink results folder to Google Drive so every checkpoint & JSONL survives runtime disconnects
    res_link = local_root / "results"
    if not res_link.exists():
        res_link.symlink_to(drive_root, target_is_directory=True)

    # Download SubtleBench-400 if not present
    sb_manifest = data_dir / "vlm_subtlebench" / "manifest_400.jsonl"
    if not sb_manifest.exists() and (src_dir / "download_subtlebench.py").exists():
        subprocess.run([sys.executable, "-u", str(src_dir / "download_subtlebench.py")], env=env, check=True)

    # Ensure perceptual scene-disjoint split exists
    subprocess.run([sys.executable, "-u", str(src_dir / "splits_and_ood.py")], env=env, check=True)

    trainer = str(src_dir / "train_neural_bypass.py")
    common = ["--family", "qwen3vl", "--model-dir", str(model_local), "--max-pixels", str(args.max_pixels)]

    jobs = [
        ("qwen8b_bf16_native_B0", ["--arch", "frozen_b0"]),
        ("qwen8b_bf16_native_T1_LLM_LoRA_r32", ["--arch", "lora_only", "--lora-r", "32", "--lora-alpha", "64", "--epochs", str(args.epochs)]),
        ("qwen8b_bf16_native_T2_LateDelta_LoRA", ["--arch", "late_delta", "--lora-r", "16", "--lora-alpha", "32", "--d-hid", "384", "--epochs", str(args.epochs)]),
        ("qwen8b_bf16_native_T3_EarlyBypass_LoRA", ["--arch", "early_bypass", "--lora-r", "16", "--lora-alpha", "32", "--d-hid", "384", "--epochs", str(args.epochs), "--eval-plus-roi"]),
    ]

    for exp_name, extra in jobs:
        sum_file = drive_root / "audits" / f"{exp_name}_summary.json"
        if sum_file.exists():
            print(f"[SKIP] {exp_name} already completed in Drive -> {sum_file}", flush=True)
            continue
        cmd = [sys.executable, "-u", trainer, "--exp-name", exp_name] + common + extra
        print(f"\n[A100 RUN] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
