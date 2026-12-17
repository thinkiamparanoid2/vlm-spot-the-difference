"""Centralized F:-drive environment and seed configuration.

Must be imported BEFORE `transformers`, `huggingface_hub`, or `torchhub`
so zero cache bytes ever land on C: drive.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("VLM_DIFF_ROOT", str(Path(__file__).resolve().parent.parent)))
CACHE_ROOT = PROJECT_ROOT / ".cache"
DATA_DIR = PROJECT_ROOT / "data"
VDIFF_DIR = DATA_DIR / "vdiff_bench"
NEG_CTRL_DIR = DATA_DIR / "negative_controls"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
AUDITS_DIR = RESULTS_DIR / "audits"
RUNS_DIR = RESULTS_DIR / "runs"
LOGS_DIR = RESULTS_DIR / "logs"
FIGURES_DIR = RESULTS_DIR / "figures"

# Pin every library cache strictly onto F:\vlm-spot-the-difference\.cache
os.environ["HF_HOME"] = str(CACHE_ROOT / "hf")
os.environ["HF_HUB_CACHE"] = str(CACHE_ROOT / "hf" / "hub")
os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
os.environ["PIP_CACHE_DIR"] = str(CACHE_ROOT / "pip")
os.environ["TMP"] = str(CACHE_ROOT / "tmp")
os.environ["TEMP"] = str(CACHE_ROOT / "tmp")
(CACHE_ROOT / "tmp").mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
