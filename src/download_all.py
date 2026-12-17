"""Resumable F:-only downloader for Qwen3-VL-2B-Instruct and all 9 VDiff-Bench shards."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402


def log(msg: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)


def main() -> None:
    t0 = time.time()
    model_dir = env_config.MODELS_DIR / "Qwen3-VL-2B-Instruct"
    log(f"Step 1/2: Downloading Qwen/Qwen3-VL-2B-Instruct -> {model_dir}")
    snapshot_download(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        local_dir=str(model_dir),
        max_workers=4,
    )
    safetensor_path = model_dir / "model.safetensors"
    assert safetensor_path.exists(), "model.safetensors missing after download!"
    log(f"Model ready: {safetensor_path.stat().st_size / (1024**3):.2f} GiB")

    log(f"Step 2/2: Downloading all 9 VDiff-Bench parquet shards -> {env_config.VDIFF_DIR}")
    hf_hub_download(
        repo_id="elaine1wan/image_diff_data",
        repo_type="dataset",
        filename="README.md",
        local_dir=str(env_config.VDIFF_DIR),
    )
    for idx in range(9):
        fname = f"data/train-{idx:05d}-of-00009.parquet"
        t_s = time.time()
        p = Path(
            hf_hub_download(
                repo_id="elaine1wan/image_diff_data",
                repo_type="dataset",
                filename=fname,
                local_dir=str(env_config.VDIFF_DIR),
            )
        )
        log(f"  Shard {idx}/8 ready ({p.stat().st_size / (1024**2):.1f} MiB) in {time.time() - t_s:.1f}s")

    log(f"ALL DOWNLOADS COMPLETE in {(time.time() - t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
