"""Automated unit & anti-shortcut checks for vlm-spot-the-difference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataset_io  # noqa: E402
import diff_signals  # noqa: E402
import env_config  # noqa: E402
import run_benchmark  # noqa: E402


def test_f_drive_cache_isolation() -> None:
    import os

    for var in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "PIP_CACHE_DIR", "TMP"):
        assert os.environ[var].startswith(r"F:\vlm-spot-the-difference\.cache"), (
            f"{var} escaped F: drive: {os.environ[var]}"
        )


def test_find_no_diff_label_rejects_partial_unchanged_clause() -> None:
    # Exact regression test from Shard 0 Row 194!
    choices = {
        "A": "The red accents on the main figure's chest have been removed.",
        "B": "There's no difference between the two images.",
        "C": "The main figure's glowing purple eyes have changed to red.",
        "D": "In the second image, the main figure's hood has pointed ears while the red accents remain unchanged.",
    }
    assert dataset_io.find_no_diff_label(choices, "row194") == "B"


def test_choice_parser() -> None:
    assert run_benchmark.parse_choice("A.") == "A"
    assert run_benchmark.parse_choice("  d ") == "D"
    assert run_benchmark.parse_choice("B)") == "B"
    assert run_benchmark.parse_choice("A or B") == "INVALID"


def test_low_level_signals_zero_false_alarm_on_identical_and_detects_shifts() -> None:
    rng = np.random.default_rng(7)
    base_arr = rng.integers(40, 200, size=(256, 256, 3), dtype=np.uint8)
    im_a = Image.fromarray(base_arr, mode="RGB")

    tau = diff_signals.calibrate_null_thresholds([im_a] * 10)
    # Identical image must never trigger low-level diagnostic
    sig_same = diff_signals.extract_low_level_signals(im_a, im_a)
    assert diff_signals.format_low_level_diagnostic(sig_same, tau) is None

    # Chromatic shift (+20 R, -15 B) must trigger chromatic diagnostic
    shifted_arr = np.clip(base_arr.astype(np.int16) + np.array([22, 0, -18]), 0, 255).astype(np.uint8)
    sig_color = diff_signals.extract_low_level_signals(im_a, Image.fromarray(shifted_arr, mode="RGB"))
    note_color = diff_signals.format_low_level_diagnostic(sig_color, tau)
    assert note_color is not None and "chromatic RGB balance" in note_color


def test_true_negative_and_jitter_controls_flip_ground_truth_properly() -> None:
    s0 = env_config.VDIFF_DIR / "data" / "train-00000-of-00009.parquet"
    item = next(dataset_io.iter_vdiff_shards([s0]))
    assert item.ground_truth != item.no_diff_label

    tn = dataset_io.make_true_negative(item)
    assert tn.ground_truth == tn.no_diff_label
    assert tn.image_1.size == tn.image_2.size

    jn = dataset_io.make_jitter_negative(item)
    assert jn.ground_truth == jn.no_diff_label
    assert jn.image_1.size == jn.image_2.size

    jc = dataset_io.make_jitter_changed(item)
    assert jc.ground_truth == item.ground_truth
    assert jc.image_1.size == jc.image_2.size


def test_visual_diff_card_and_adaptive_bbox() -> None:
    import vit_probing

    rng = np.random.default_rng(11)
    arr = rng.integers(40, 200, size=(256, 256, 3), dtype=np.uint8)
    im_a = Image.fromarray(arr, mode="RGB")
    card = diff_signals.make_visual_diff_card(im_a, im_a, panel_size=128)
    assert card.size == (260, 128)
    # Identical images must yield neutral mid-gray (128) on left panel
    left = np.asarray(card.crop((0, 0, 128, 128)))
    assert abs(float(left.mean()) - 128.0) < 1.0

    # Adaptive bbox must localize a compact off-center cluster accurately
    grid = np.zeros((20, 20), dtype=np.float32)
    grid[2:5, 14:17] = 1.0
    box, pk = vit_probing._adaptive_bbox_on_grid(grid)
    assert pk > 0.5 and box[0] > 0.45 and box[3] < 0.55

