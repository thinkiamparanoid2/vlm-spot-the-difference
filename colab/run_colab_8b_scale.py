"""Self-contained Colab Pro (L4 22.5GB / A100 40-80GB) scaling script for Qwen3-VL-8B-Instruct.

Usage inside Google Colab (after mounting Google Drive & uploading/cloning `src/`):
    !pip install -q transformers>=5.0 accelerate huggingface_hub pyarrow qwen-vl-utils scipy scikit-learn
    !python run_colab_8b_scale.py --drive-root /content/drive/MyDrive/vlm-spot-the-difference --model-id Qwen/Qwen3-VL-8B-Instruct --max-per-cat 0 --neg-per-cat 30

Every completed sample flushes immediately to Google Drive so Colab disconnects lose 0 work.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-root", type=str, required=True, help="Persistent Google Drive folder for results/checkpoints")
    ap.add_argument("--src-dir", type=str, default="./src")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--run-name", type=str, default="full_vdiff_qwen3vl_8b")
    ap.add_argument("--max-per-cat", type=int, default=0)
    ap.add_argument("--neg-per-cat", type=int, default=30)
    args = ap.parse_args()

    drive_root = Path(args.drive_root)
    local_cache = Path("/content/vlm_cache")
    data_dir = local_cache / "vdiff_bench"
    (drive_root / "runs").mkdir(parents=True, exist_ok=True)
    (drive_root / "audits").mkdir(parents=True, exist_ok=True)
    (drive_root / "figures").mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    os.environ["VLM_DIFF_ROOT"] = str(local_cache)
    os.environ["HF_HOME"] = str(local_cache / "hf")
    os.environ["HF_HUB_CACHE"] = str(local_cache / "hf" / "hub")

    from huggingface_hub import hf_hub_download, snapshot_download

    print(f"[Colab] Downloading {args.model_id} to local NVMe ({local_cache})...", flush=True)
    model_local = local_cache / args.model_id.replace("/", "__")
    snapshot_download(repo_id=args.model_id, local_dir=str(model_local), max_workers=8)

    print("[Colab] Downloading VDiff-Bench 9 shards to local NVMe...", flush=True)
    for idx in range(9):
        hf_hub_download(
            repo_id="elaine1wan/image_diff_data",
            repo_type="dataset",
            filename=f"data/train-{idx:05d}-of-00009.parquet",
            local_dir=str(data_dir),
        )

    # Patch env_config paths dynamically for Colab + Drive persistence
    sys.path.insert(0, str(Path(args.src_dir).resolve()))
    import env_config

    env_config.VDIFF_DIR = data_dir
    env_config.RUNS_DIR = drive_root / "runs"
    env_config.AUDITS_DIR = drive_root / "audits"
    env_config.FIGURES_DIR = drive_root / "figures"

    import run_benchmark

    sys.argv = [
        "run_benchmark.py",
        "--run-name",
        args.run_name,
        "--model-dir",
        str(model_local),
        "--methods",
        "B0",
        "B1_pixel_roi_gated",
        "B2_early_vit_roi",
        "B3a_patch1to1_only",
        "B3b_visual_diff_card",
        "DeltaGate_v2",
        "DeltaGate_v2_SymGate",
        "DeltaGate_v3_Joint",
        "--max-per-cat",
        str(args.max_per_cat),
        "--neg-per-cat",
        str(args.neg_per_cat),
    ]
    run_benchmark.main()


if __name__ == "__main__":
    main()
