"""Perceptual + Byte Scene-Disjoint Train/Val/Test Split & Symmetric Unseen OOD Controls.

Guarantees ZERO shared or near-duplicate base scenes across train, val, and test by computing
connected components over BOTH raw image SHA-1 hashes AND 16x16 RGB perceptual thumbnails
(`MAE < 9.0 / 255.0`), grouping re-encoded JPEGs (OmniDiff) and stationary CCTV views (Spot-the-Diff)
into the same cluster before stratified assignment.

All OOD perturbations randomize whether Image A or Image B receives the nuisance (50/50 deterministic
by item ID) to prevent directional A-vs-B codec/noise shortcuts.
"""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import dataset_io
import env_config

SPLIT_PATH = env_config.DATA_DIR / "splits" / "vdiff_scene_disjoint_split.json"
PERCEPTUAL_MAE_THRESH = 9.0  # on [0, 255] 16x16 RGB scale


def sha1_hex16(raw_bytes: bytes) -> str:
    return hashlib.sha1(raw_bytes).hexdigest()[:16]


def _thumb16_vec(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        t = im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
        return np.asarray(t, dtype=np.float32).reshape(-1)


def build_and_lock_scene_disjoint_split(
    items: list[dataset_io.DiffItem] | None = None,
    train_frac: float = 0.55,
    val_frac: float = 0.15,
    mae_thresh: float = PERCEPTUAL_MAE_THRESH,
    seed: int = 20261216,
    save_path: Path = SPLIT_PATH,
) -> dict:
    """Build connected-component scene-disjoint split uniting exact SHA-1 AND perceptual near-duplicates."""
    if items is None:
        items = list(dataset_io.iter_vdiff_shards(decode_images=False))

    parent: dict[str, str] = {}
    unique_thumbs: dict[str, np.ndarray] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    item_img_hashes: dict[str, tuple[str, str]] = {}
    for it in items:
        assert it._raw_bytes_1 is not None and it._raw_bytes_2 is not None
        h1 = sha1_hex16(it._raw_bytes_1)
        h2 = sha1_hex16(it._raw_bytes_2)
        if h1 not in unique_thumbs:
            unique_thumbs[h1] = _thumb16_vec(it._raw_bytes_1)
            parent[h1] = h1
        if h2 not in unique_thumbs:
            unique_thumbs[h2] = _thumb16_vec(it._raw_bytes_2)
            parent[h2] = h2
        union(h1, h2)
        item_img_hashes[it.id] = (h1, h2)

    # All-pairs 16x16 RGB MAE check across unique raw images (~2,609 images -> <0.5s vectorized)
    all_hashes = sorted(unique_thumbs.keys())
    mat = np.stack([unique_thumbs[h] for h in all_hashes], axis=0)  # (U, 768)
    n_u = len(all_hashes)
    perceptual_merges = 0
    chunk = 256
    for i0 in range(0, n_u, chunk):
        i1 = min(n_u, i0 + chunk)
        # (chunk, U) mean absolute difference
        dists = np.abs(mat[i0:i1, None, :] - mat[None, :, :]).mean(axis=-1)
        ii, jj = np.where(dists < mae_thresh)
        for r_off, c_idx in zip(ii.tolist(), jj.tolist()):
            r_idx = i0 + r_off
            if r_idx < c_idx:
                if find(all_hashes[r_idx]) != find(all_hashes[c_idx]):
                    union(all_hashes[r_idx], all_hashes[c_idx])
                    perceptual_merges += 1

    clusters: dict[str, list[dataset_io.DiffItem]] = defaultdict(list)
    for it in items:
        h1, _ = item_img_hashes[it.id]
        clusters[find(h1)].append(it)

    cat_to_clusters: dict[str, list[tuple[str, list[dataset_io.DiffItem]]]] = defaultdict(list)
    for cid in sorted(clusters.keys()):
        c_items = sorted(clusters[cid], key=lambda x: x.id)
        maj_cat = Counter(x.category for x in c_items).most_common(1)[0][0]
        cat_to_clusters[maj_cat].append((cid, c_items))

    rng = np.random.default_rng(seed)
    id_to_split: dict[str, str] = {}

    for cat in sorted(cat_to_clusters.keys()):
        clist = list(cat_to_clusters[cat])
        perm = rng.permutation(len(clist))
        clist = [clist[i] for i in perm]
        total_cat_items = sum(len(ci) for _, ci in clist)
        target_train = round(total_cat_items * train_frac)
        target_val = round(total_cat_items * val_frac)

        n_tr, n_va = 0, 0
        for _, c_items in clist:
            if n_tr < target_train:
                sp = "train"
                n_tr += len(c_items)
            elif n_va < target_val:
                sp = "val"
                n_va += len(c_items)
            else:
                sp = "test"
            for x in c_items:
                id_to_split[x.id] = sp

    split_img_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_cat_counts: dict[str, dict[str, int]] = {
        "train": defaultdict(int),
        "val": defaultdict(int),
        "test": defaultdict(int),
    }
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for it in items:
        sp = id_to_split[it.id]
        h1, h2 = item_img_hashes[it.id]
        split_img_sets[sp].add(h1)
        split_img_sets[sp].add(h2)
        split_cat_counts[sp][it.category] += 1
        split_ids[sp].append(it.id)

    assert len(split_img_sets["train"] & split_img_sets["val"]) == 0
    assert len(split_img_sets["train"] & split_img_sets["test"]) == 0
    assert len(split_img_sets["val"] & split_img_sets["test"]) == 0

    # Verify minimum cross-split perceptual 16x16 RGB MAE >= mae_thresh
    def min_cross_mae(sa: set[str], sb: set[str]) -> float:
        ma = np.stack([unique_thumbs[h] for h in sorted(sa)], axis=0)
        mb = np.stack([unique_thumbs[h] for h in sorted(sb)], axis=0)
        best = 999.0
        for k0 in range(0, len(ma), 256):
            d = np.abs(ma[k0 : k0 + 256, None, :] - mb[None, :, :]).mean(axis=-1)
            best = min(best, float(d.min()))
        return round(best, 3)

    min_tr_te = min_cross_mae(split_img_sets["train"], split_img_sets["test"])
    min_tr_va = min_cross_mae(split_img_sets["train"], split_img_sets["val"])
    min_va_te = min_cross_mae(split_img_sets["val"], split_img_sets["test"])
    assert min_tr_te >= mae_thresh and min_tr_va >= mae_thresh and min_va_te >= mae_thresh, (
        f"Perceptual leak detected: {(min_tr_te, min_tr_va, min_va_te)} < {mae_thresh}"
    )

    manifest = {
        "version": "v2_perceptual_scene_disjoint",
        "seed": seed,
        "perceptual_16x16_mae_thresh": mae_thresh,
        "perceptual_cluster_merges": perceptual_merges,
        "min_cross_split_16x16_mae": {
            "train_vs_test": min_tr_te,
            "train_vs_val": min_tr_va,
            "val_vs_test": min_va_te,
        },
        "total_items": len(items),
        "total_connected_scene_clusters": len(clusters),
        "counts": {k: len(v) for k, v in split_ids.items()},
        "unique_raw_images_per_split": {k: len(v) for k, v in split_img_sets.items()},
        "zero_image_overlap_verified": True,
        "zero_perceptual_near_dup_verified": True,
        "category_counts": {k: dict(sorted(v.items())) for k, v in split_cat_counts.items()},
        "splits": {k: sorted(v) for k, v in split_ids.items()},
        "id_to_split": {k: id_to_split[k] for k in sorted(id_to_split.keys())},
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_locked_split(path: Path = SPLIT_PATH) -> dict:
    if not path.exists():
        return build_and_lock_scene_disjoint_split(save_path=path)
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("version") != "v2_perceptual_scene_disjoint":
        return build_and_lock_scene_disjoint_split(save_path=path)
    return m


def _det_rng_for_id(item_id: str, salt: int = 0) -> np.random.Generator:
    digest = hashlib.sha256(f"{item_id}::{salt}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def apply_ood_geom_webp(
    img_a: Image.Image,
    img_b: Image.Image,
    item_id: str,
    max_deg: float = 0.35,
    inset_frac: float = 0.012,
    webp_quality: int = 84,
) -> tuple[Image.Image, Image.Image]:
    """Symmetric unseen OOD geometric + WebP nuisance (50% perturbs A, 50% perturbs B)."""
    w, h = img_a.size
    if img_b.size != (w, h):
        img_b = img_b.resize((w, h), Image.Resampling.BICUBIC)
    rng = _det_rng_for_id(item_id, salt=101)
    angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.20, max_deg))
    perturb_first = bool(rng.integers(0, 2) == 0)

    src_pert = img_a if perturb_first else img_b
    src_clean = img_b if perturb_first else img_a
    rot = src_pert.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)

    mx = max(4, int(round(w * inset_frac)))
    my = max(4, int(round(h * inset_frac)))
    if w <= 2 * mx + 32 or h <= 2 * my + 32:
        c_clean, c_pert = src_clean.copy(), rot.copy()
    else:
        c_clean = src_clean.crop((mx, my, w - mx, h - my))
        zx = max(1, int(round(w * 0.0020)))
        zy = max(1, int(round(h * 0.0020)))
        c_pert = rot.crop((mx + zx, my + zy, w - mx - zx, h - my - zy)).resize(
            c_clean.size, Image.Resampling.BICUBIC
        )

    buf = io.BytesIO()
    c_pert.save(buf, format="WEBP", quality=webp_quality)
    buf.seek(0)
    with Image.open(buf) as wb:
        c_webp = wb.convert("RGB")

    return (c_webp, c_clean) if perturb_first else (c_clean, c_webp)


def apply_ood_sensor_iso(
    img_a: Image.Image,
    img_b: Image.Image,
    item_id: str,
    noise_sigma: float = 2.2,
) -> tuple[Image.Image, Image.Image]:
    """Symmetric unseen OOD ISP / sensor read-noise nuisance (50% perturbs A, 50% perturbs B)."""
    if img_b.size != img_a.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.BICUBIC)
    rng = _det_rng_for_id(item_id, salt=202)
    perturb_first = bool(rng.integers(0, 2) == 0)
    target = img_a if perturb_first else img_b
    other = img_b if perturb_first else img_a

    arr = np.asarray(target, dtype=np.float32) / 255.0
    gamma = float(1.0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.008, 0.014))
    arr = np.power(np.clip(arr, 0.0, 1.0), gamma)

    rb_tilt = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.004, 0.007))
    gains = np.array([1.0 + rb_tilt, 1.0, 1.0 - rb_tilt], dtype=np.float32)
    arr = arr * gains[None, None, :]

    noise = rng.normal(0.0, noise_sigma / 255.0, size=arr.shape).astype(np.float32)
    out = np.clip((arr + noise) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    pert_im = Image.fromarray(out, mode="RGB")
    return (pert_im, other.copy()) if perturb_first else (other.copy(), pert_im)


def make_ood_geom_negative(item: dataset_io.DiffItem) -> dataset_io.DiffItem:
    im1, _ = item.ensure_decoded()
    oa, ob = apply_ood_geom_webp(im1, im1, item.id)
    item.release_images()
    return dataset_io.DiffItem(
        id=f"oodgeom_{item.id}",
        pair_hash=f"oodgeom_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.no_diff_label,
        no_diff_label=item.no_diff_label,
        suite="ood_geom_negative",
        image_1=oa,
        image_2=ob,
    )


def make_ood_sensor_negative(item: dataset_io.DiffItem) -> dataset_io.DiffItem:
    im1, _ = item.ensure_decoded()
    oa, ob = apply_ood_sensor_iso(im1, im1, item.id)
    item.release_images()
    return dataset_io.DiffItem(
        id=f"oodiso_{item.id}",
        pair_hash=f"oodiso_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.no_diff_label,
        no_diff_label=item.no_diff_label,
        suite="ood_sensor_negative",
        image_1=oa,
        image_2=ob,
    )


def make_ood_geom_changed(item: dataset_io.DiffItem) -> dataset_io.DiffItem:
    im1, im2 = item.ensure_decoded()
    oa, ob = apply_ood_geom_webp(im1, im2, item.id)
    item.release_images()
    return dataset_io.DiffItem(
        id=f"oodchg_{item.id}",
        pair_hash=f"oodchg_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.ground_truth,
        no_diff_label=item.no_diff_label,
        suite="ood_geom_changed",
        image_1=oa,
        image_2=ob,
    )


if __name__ == "__main__":
    m = build_and_lock_scene_disjoint_split()
    print(f"Locked perceptual scene-disjoint split -> {SPLIT_PATH}")
    print("Perceptual cluster merges:", m["perceptual_cluster_merges"])
    print("Total clusters:", m["total_connected_scene_clusters"])
    print("Min cross-split 16x16 MAE:", m["min_cross_split_16x16_mae"])
    print("Counts:", m["counts"])
