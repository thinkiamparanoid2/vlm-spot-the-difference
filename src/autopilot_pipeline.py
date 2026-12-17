"""End-to-end verified autopilot pipeline:
1. Audits all 9 VDiff-Bench shards against published Table 1 counts (1,756 questions).
2. Runs Stratified Proof-Gate (10 categories x 25 = 250 official + True-Negative + Jitter suites) + 25-stage ViT Probe.
3. Launches Full 1,756-question VDiff-Bench + 300 True-Negative + 380 Jitter 24/7 evaluation (resumable per sample).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_io  # noqa: E402
import env_config  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def verify_full_dataset() -> dict:
    log("Stage 0: Auditing all 9 VDiff-Bench parquet shards against published Table 1...")
    audit_path = env_config.AUDITS_DIR / "vdiff_full_audit.json"
    summary = dataset_io.audit_shards(save_json=audit_path)
    log(json.dumps(summary, indent=2))

    assert summary["total_questions"] == 1756, (
        f"Expected 1,756 VDiff-Bench questions, got {summary['total_questions']}"
    )
    for cat, exp_n in dataset_io.EXPECTED_CATEGORY_COUNTS.items():
        got_n = summary["category_counts"].get(cat, 0)
        assert got_n == exp_n, f"Category {cat!r}: expected {exp_n}, got {got_n}"
    log("Stage 0 PASSED: All 1,756 questions and all 10 category counts match published Table 1 100%.")
    return summary


def run_stage(cmd: list[str], stage_name: str) -> None:
    log(f"Starting {stage_name}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"{stage_name} failed with exit code {proc.returncode}")
    log(f"Completed {stage_name} cleanly.")


def main() -> None:
    verify_full_dataset()
    py = str(env_config.PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
    runner = str(env_config.PROJECT_ROOT / "src" / "run_benchmark.py")

    # Stage 1: Fast Proof-Gate across all 6 ablation arms + white-box 25-stage ViT survival plot
    run_stage(
        [
            py,
            runner,
            "--run-name",
            "proof_gate_qwen3vl_2b",
            "--max-per-cat",
            "25",
            "--neg-per-cat",
            "10",
        ],
        "Stage 1 (Proof-Gate 6-Arm Ablation + 25-Stage ViT Probe)",
    )

    # Stage 2: Full 1,756-question VDiff-Bench + 300 True-Negative + Jitter suite (core methods)
    run_stage(
        [
            py,
            runner,
            "--run-name",
            "full_vdiff_qwen3vl_2b",
            "--methods",
            "B_text",
            "B0",
            "B1_pixel_roi",
            "B2_vit_roi",
            "B3_lowlevel",
            "DeltaGate",
            "--max-per-cat",
            "0",
            "--neg-per-cat",
            "30",
        ],
        "Stage 2 (Full 1,756 VDiff-Bench + 300 True-Negative + Jitter Suite)",
    )


if __name__ == "__main__":
    main()
