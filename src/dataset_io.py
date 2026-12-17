"""Zero-duplication VDiff-Bench Parquet streamer, schema auditor, and control-suite builder."""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

import env_config

SEMANTIC_CATEGORIES = {
    "change of position",
    "change of motion",
    "change of color (regional)",
    "appear / disappear",
    "substitution and size",
    "ocr",
}

LOW_LEVEL_CATEGORIES = {
    "change of color (whole image)",
    "change of noise / resolution",
    "change of texture",
    "illumination",
}

EXPECTED_CATEGORY_COUNTS = {
    "change of position": 158,
    "change of motion": 138,
    "change of color (regional)": 170,
    "change of color (whole image)": 147,
    "appear / disappear": 201,
    "change of noise / resolution": 150,
    "change of texture": 177,
    "substitution and size": 199,
    "ocr": 221,
    "illumination": 195,
}

_NO_DIFF_RE = re.compile(
    r"^\s*(?:there(?:'s|’s|\s+is)\s+no\s+(?:visual\s+)?difference|no\s+(?:visual\s+)?difference\b|the\s+(?:two\s+)?images\s+are\s+(?:completely\s+)?identical)\b",
    re.IGNORECASE,
)


@dataclass
class DiffItem:
    id: str
    pair_hash: str
    category: str
    group: str  # "semantic" or "low_level"
    choices: dict[str, str]
    ground_truth: str
    no_diff_label: str
    suite: str  # "vdiff_official" | "true_negative" | "jitter_negative" | "jitter_changed"
    image_1: Image.Image | None = None
    image_2: Image.Image | None = None
    _raw_bytes_1: bytes | None = None
    _raw_bytes_2: bytes | None = None

    def ensure_decoded(self) -> tuple[Image.Image, Image.Image]:
        if self.image_1 is None:
            assert self._raw_bytes_1 is not None
            with Image.open(io.BytesIO(self._raw_bytes_1)) as im:
                self.image_1 = im.convert("RGB")
        if self.image_2 is None:
            assert self._raw_bytes_2 is not None
            with Image.open(io.BytesIO(self._raw_bytes_2)) as im:
                self.image_2 = im.convert("RGB")
        return self.image_1, self.image_2

    def release_images(self) -> None:
        if self._raw_bytes_1 is not None:
            self.image_1 = None
        if self._raw_bytes_2 is not None:
            self.image_2 = None


def normalize_category(cat: str) -> str:
    c = cat.strip().lower()
    # Map minor casing/punctuation variants deterministically
    aliases = {
        "ocr/text": "ocr",
        "substitution/size": "substitution and size",
        "appearance/disappearance": "appear / disappear",
    }
    return aliases.get(c, c)


def category_group(cat_norm: str) -> str:
    if cat_norm in SEMANTIC_CATEGORIES:
        return "semantic"
    if cat_norm in LOW_LEVEL_CATEGORIES:
        return "low_level"
    raise ValueError(f"Unknown VDiff-Bench category: {cat_norm!r}")


def find_no_diff_label(choices: dict[str, str], item_id: str = "") -> str:
    hits = [k for k, text in choices.items() if _NO_DIFF_RE.search(text or "")]
    if len(hits) != 1:
        raise AssertionError(
            f"Item {item_id}: expected exactly 1 'no difference' option, got {hits} in {choices}"
        )
    return hits[0]


def _decode_rgb(img_struct: dict) -> Image.Image:
    raw = img_struct["bytes"]
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def iter_vdiff_shards(
    shard_paths: list[Path] | None = None,
    decode_images: bool = True,
) -> Iterator[DiffItem]:
    if shard_paths is None:
        shard_paths = sorted((env_config.VDIFF_DIR / "data").glob("train-*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"No parquet shards found under {env_config.VDIFF_DIR / 'data'}")

    cols = ["id", "choices", "ground_truth", "category", "image_1", "image_2"]
    for sp in shard_paths:
        pf = pq.ParquetFile(sp)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=cols)
            ids = tbl.column("id").to_pylist()
            choices_col = tbl.column("choices").to_pylist()
            gts = tbl.column("ground_truth").to_pylist()
            cats = tbl.column("category").to_pylist()
            im1_col = tbl.column("image_1").to_pylist()
            im2_col = tbl.column("image_2").to_pylist()

            for item_id, ch, gt, cat, im1_s, im2_s in zip(
                ids, choices_col, gts, cats, im1_col, im2_col
            ):
                cat_norm = normalize_category(cat)
                grp = category_group(cat_norm)
                gt_clean = gt.strip().upper()
                assert gt_clean in ("A", "B", "C", "D"), f"Bad GT {gt!r} on {item_id}"
                no_diff = find_no_diff_label(ch, item_id)
                assert gt_clean != no_diff, (
                    f"Official VDiff-Bench item {item_id} unexpectedly has GT == no_diff ({gt_clean})"
                )

                h = hashlib.sha1()
                h.update(im1_s["bytes"])
                h.update(b"||")
                h.update(im2_s["bytes"])
                pair_hash = h.hexdigest()[:16]

                img1 = _decode_rgb(im1_s) if decode_images else None
                img2 = _decode_rgb(im2_s) if decode_images else None

                yield DiffItem(
                    id=item_id,
                    pair_hash=pair_hash,
                    category=cat_norm,
                    group=grp,
                    choices=dict(ch),
                    ground_truth=gt_clean,
                    no_diff_label=no_diff,
                    suite="vdiff_official",
                    image_1=img1,
                    image_2=img2,
                    _raw_bytes_1=None if decode_images else im1_s["bytes"],
                    _raw_bytes_2=None if decode_images else im2_s["bytes"],
                )


def apply_micro_jitter_and_jpeg(
    img_a: Image.Image,
    img_b: Image.Image,
    dx: int = 2,
    dy: int = 1,
    jpeg_quality: int = 85,
) -> tuple[Image.Image, Image.Image]:
    """Simulate realistic 2px camera micro-shift + web JPEG re-save without black borders."""
    w1, h1 = img_a.size
    w2, h2 = img_b.size
    if (w1, h1) != (w2, h2):
        img_b = img_b.resize((w1, h1), Image.Resampling.BICUBIC)
    if w1 <= dx + 8 or h1 <= dy + 8:
        return img_a.copy(), img_b.copy()

    crop_a = img_a.crop((0, 0, w1 - dx, h1 - dy))
    crop_b = img_b.crop((dx, dy, w1, h1))
    buf = io.BytesIO()
    crop_b.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    with Image.open(buf) as jb:
        crop_b_jpeg = jb.convert("RGB")
    return crop_a, crop_b_jpeg


def make_true_negative(item: DiffItem) -> DiffItem:
    im1, _ = item.ensure_decoded()
    out = DiffItem(
        id=f"tn_{item.id}",
        pair_hash=f"tn_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.no_diff_label,
        no_diff_label=item.no_diff_label,
        suite="true_negative",
        _raw_bytes_1=item._raw_bytes_1,
        _raw_bytes_2=item._raw_bytes_1,
        image_1=None if item._raw_bytes_1 is not None else im1.copy(),
        image_2=None if item._raw_bytes_1 is not None else im1.copy(),
    )
    item.release_images()
    return out


def make_jitter_negative(item: DiffItem, dx: int = 2, dy: int = 1, jpeg_quality: int = 85) -> DiffItem:
    im1, _ = item.ensure_decoded()
    ja, jb = apply_micro_jitter_and_jpeg(im1, im1, dx=dx, dy=dy, jpeg_quality=jpeg_quality)
    item.release_images()
    return DiffItem(
        id=f"jitneg_{item.id}",
        pair_hash=f"jitneg_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.no_diff_label,
        no_diff_label=item.no_diff_label,
        suite="jitter_negative",
        image_1=ja,
        image_2=jb,
    )


def make_jitter_changed(item: DiffItem, dx: int = 2, dy: int = 1, jpeg_quality: int = 85) -> DiffItem:
    im1, im2 = item.ensure_decoded()
    ja, jb = apply_micro_jitter_and_jpeg(im1, im2, dx=dx, dy=dy, jpeg_quality=jpeg_quality)
    item.release_images()
    return DiffItem(
        id=f"jitchg_{item.id}",
        pair_hash=f"jitchg_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.ground_truth,
        no_diff_label=item.no_diff_label,
        suite="jitter_changed",
        image_1=ja,
        image_2=jb,
    )


def audit_shards(shard_paths: list[Path] | None = None, save_json: Path | None = None) -> dict:
    cat_counts: dict[str, int] = {}
    gt_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    nodiff_pos_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    pair_hashes: set[str] = set()
    sizes: list[tuple[int, int]] = []
    size_mismatches = 0
    total = 0

    for item in iter_vdiff_shards(shard_paths=shard_paths, decode_images=True):
        total += 1
        cat_counts[item.category] = cat_counts.get(item.category, 0) + 1
        gt_counts[item.ground_truth] += 1
        nodiff_pos_counts[item.no_diff_label] += 1
        pair_hashes.add(item.pair_hash)
        assert item.image_1 is not None and item.image_2 is not None
        sizes.append(item.image_1.size)
        if item.image_1.size != item.image_2.size:
            size_mismatches += 1

    ws = [s[0] for s in sizes]
    hs = [s[1] for s in sizes]
    summary = {
        "total_questions": total,
        "distinct_image_pairs": len(pair_hashes),
        "category_counts": cat_counts,
        "ground_truth_distribution": gt_counts,
        "no_diff_option_distribution": nodiff_pos_counts,
        "size_mismatches_between_A_and_B": size_mismatches,
        "width_min_median_max": [int(min(ws)), float(np.median(ws)), int(max(ws))] if ws else [],
        "height_min_median_max": [int(min(hs)), float(np.median(hs)), int(max(hs))] if hs else [],
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
