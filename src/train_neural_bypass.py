"""End-to-End Perceptual Scene-Disjoint Trainer & Multi-Suite Evaluator for Neural Cross-Image Bypass VLMs.

Incorporates all 6 adversarial audit safeguards:
  1. FP32 master weights on all LoRA and Bypass parameters (zero bfloat16 AdamW underflow).
  2. Perceptual + SHA-1 scene-disjoint split (`min cross-split 16x16 MAE >= 9.0/255`).
  3. Stratified sampling across all 10 categories for `val_neg`, OOD controls, and subsets.
  4. Symmetric bilateral micro-nuisance applied to BOTH `no_diff` AND `changed` train pairs (and
     randomizing A/B/both shift + JPEG) so zero nuisance->no_diff or B-only codec shortcut exists.
  5. Fresh eval JSONL overwrite on training completion + strict two-way checkpoint verification + 4-bit device safety.
  6. Parameter-matched / parameter-superior `T1 (r=24)` vs `T2 (r=16 + LateDelta)` vs `T3 (r=16 + EarlyBypass)`
     plus matched zero-shot `B0_aligned_fast` baseline under identical preprocessing & 4-logit decoding.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

import dataset_io  # noqa: E402
import diff_signals  # noqa: E402
import internvl_adapter  # noqa: E402
import neural_bypass  # noqa: E402
import run_benchmark  # noqa: E402
import run_subtlebench  # noqa: E402
import splits_and_ood  # noqa: E402
import vit_probing  # noqa: E402


def align_and_cap_pair(
    img_a: Image.Image,
    img_b: Image.Image,
    max_pixels: int = 576 * 32 * 32,
) -> tuple[Image.Image, Image.Image]:
    """Ensure identical spatial dimensions between Image A and Image B so patch grids align 1:1."""
    im_a = run_benchmark.cap_image_pixels(img_a, max_pixels)
    img_b_matched = img_b.resize(img_a.size, Image.Resampling.BICUBIC) if img_b.size != img_a.size else img_b
    im_b = run_benchmark.cap_image_pixels(img_b_matched, max_pixels)
    if im_b.size != im_a.size:
        im_b = im_b.resize(im_a.size, Image.Resampling.BICUBIC)
    return im_a, im_b


def build_clean_pair_messages(
    item: dataset_io.DiffItem,
    max_pixels: int = 576 * 32 * 32,
    use_early_roi_box: tuple[float, float, float, float] | None = None,
    crop_max_pixels: int = 256 * 32 * 32,
) -> list[dict]:
    """100% pure visual VLM prompt (ZERO OpenCV notes, ZERO prompt hints)."""
    im1, im2 = item.ensure_decoded()
    im_a, im_b = align_and_cap_pair(im1, im2, max_pixels=max_pixels)
    opts = run_benchmark.format_options_block(item.choices)

    if use_early_roi_box is None:
        content = [
            {"type": "image", "image": im_a},
            {"type": "image", "image": im_b},
            {
                "type": "text",
                "text": (
                    "You are given image A and image B. "
                    "Choose the option that correctly describes a real difference between image A and image B.\n"
                    + opts
                ),
            },
        ]
        return [{"role": "user", "content": content}]

    ca, cb = diff_signals.crop_fractional_pair(im1, im2, use_early_roi_box)
    ca, cb = align_and_cap_pair(ca, cb, max_pixels=crop_max_pixels)
    content = [
        {"type": "text", "text": "Full image A and full image B:"},
        {"type": "image", "image": im_a},
        {"type": "image", "image": im_b},
        {"type": "text", "text": "Synchronized zoomed crops of the candidate changed region (A then B):"},
        {"type": "image", "image": ca},
        {"type": "image", "image": cb},
        {
            "type": "text",
            "text": (
                "You are given image A and image B. "
                "Choose the option that correctly describes a real difference between image A and image B.\n"
                + opts
            ),
        },
    ]
    return [{"role": "user", "content": content}]


def _jpeg_roundtrip(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as jb:
        return jb.convert("RGB")


def apply_symmetric_indist_nuisance(
    img_a: Image.Image,
    img_b: Image.Image,
    rng: np.random.Generator,
) -> tuple[Image.Image, Image.Image]:
    """Symmetric in-distribution micro-shift (dx, dy in {-2..2}) + JPEG (on A, B, or both).
    Eliminates both `jitter -> no_diff` and `Image-B-only codec loss` shortcuts while keeping
    WebP, rotation, scale, gamma, AWB, and ISO noise 100% unseen OOD!
    """
    w, h = img_a.size
    if img_b.size != (w, h):
        img_b = img_b.resize((w, h), Image.Resampling.BICUBIC)

    dx = int(rng.choice([-2, -1, 0, 1, 2]))
    dy = int(rng.choice([-1, 0, 1]))
    adx, ady = abs(dx), abs(dy)
    if w > adx + 16 and h > ady + 16 and (adx > 0 or ady > 0):
        ax0 = adx if dx < 0 else 0
        bx0 = adx if dx > 0 else 0
        ay0 = ady if dy < 0 else 0
        by0 = ady if dy > 0 else 0
        cw, ch = w - adx, h - ady
        ca = img_a.crop((ax0, ay0, ax0 + cw, ay0 + ch))
        cb = img_b.crop((bx0, by0, bx0 + cw, by0 + ch))
    else:
        ca, cb = img_a.copy(), img_b.copy()

    who = int(rng.integers(0, 3))  # 0: A only, 1: B only, 2: both (with distinct qualities)
    qa = int(rng.integers(86, 95))
    qb = int(rng.integers(86, 95))
    if who in (0, 2):
        ca = _jpeg_roundtrip(ca, qa)
    if who in (1, 2):
        cb = _jpeg_roundtrip(cb, qb)
    return ca, cb


def make_symmetric_train_negative(item: dataset_io.DiffItem, rng: np.random.Generator, mode: str) -> dataset_io.DiffItem:
    if mode == "identical":
        return dataset_io.make_true_negative(item)
    im1, _ = item.ensure_decoded()
    ja, jb = apply_symmetric_indist_nuisance(im1, im1, rng)
    item.release_images()
    return dataset_io.DiffItem(
        id=f"symneg_{item.id}",
        pair_hash=f"symneg_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.no_diff_label,
        no_diff_label=item.no_diff_label,
        suite="sym_train_negative",
        image_1=ja,
        image_2=jb,
    )


def make_symmetric_train_changed_jitter(item: dataset_io.DiffItem, rng: np.random.Generator) -> dataset_io.DiffItem:
    im1, im2 = item.ensure_decoded()
    ja, jb = apply_symmetric_indist_nuisance(im1, im2, rng)
    item.release_images()
    return dataset_io.DiffItem(
        id=f"symchg_{item.id}",
        pair_hash=f"symchg_{item.pair_hash}",
        category=item.category,
        group=item.group,
        choices=dict(item.choices),
        ground_truth=item.ground_truth,
        no_diff_label=item.no_diff_label,
        suite="sym_train_changed",
        image_1=ja,
        image_2=jb,
    )


def prepare_model_inputs(family: str, processor, messages: list[dict], device: torch.device, model_dtype: torch.dtype) -> dict:
    if family == "qwen3vl":
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [
            p["image"] for m in messages for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"
        ]
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
        return {k: v.to(device) for k, v in inputs.items()}
    elif family == "internvl":
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": {"crop_to_patches": False}},
        )
        return {
            k: v.to(device, dtype=model_dtype) if k == "pixel_values" else v.to(device)
            for k, v in inputs.items()
        }
    raise ValueError(f"Unknown family: {family}")


@torch.inference_mode()
def predict_choice_fast(
    family: str,
    model,
    processor,
    messages: list[dict],
    choice_token_ids: dict[str, int],
    valid_keys: tuple[str, ...] = ("A", "B", "C", "D"),
) -> tuple[str, dict[str, float]]:
    dev = next(model.parameters()).device
    inputs = prepare_model_inputs(family, processor, messages, dev, torch.bfloat16)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    last_logits = out.logits[0, -1, :].float().cpu()
    cand_logits = torch.stack([last_logits[choice_token_ids[k]] for k in valid_keys])
    probs = torch.softmax(cand_logits, dim=0).tolist()
    best_idx = int(torch.argmax(cand_logits).item())
    return valid_keys[best_idx], {k: round(float(p), 5) for k, p in zip(valid_keys, probs)}


def evaluate_val_balanced(
    family: str,
    model,
    processor,
    val_changed: list[dataset_io.DiffItem],
    val_neg: list[dataset_io.DiffItem],
    choice_token_ids: dict[str, int],
    max_pixels: int,
) -> dict:
    model.eval()
    chg_ok, chg_sem_ok, chg_sem_n, chg_low_ok, chg_low_n = 0, 0, 0, 0, 0
    for it in val_changed:
        msgs = build_clean_pair_messages(it, max_pixels=max_pixels)
        pred, _ = predict_choice_fast(family, model, processor, msgs, choice_token_ids)
        ok = int(pred == it.ground_truth)
        chg_ok += ok
        if it.group == "semantic":
            chg_sem_ok += ok
            chg_sem_n += 1
        else:
            chg_low_ok += ok
            chg_low_n += 1
        it.release_images()

    neg_ok = 0
    for it in val_neg:
        msgs = build_clean_pair_messages(it, max_pixels=max_pixels)
        pred, _ = predict_choice_fast(family, model, processor, msgs, choice_token_ids)
        neg_ok += int(pred == it.ground_truth)
        it.release_images()

    chg_acc = 100.0 * chg_ok / len(val_changed)
    neg_acc = 100.0 * neg_ok / len(val_neg)
    bal_acc = 0.5 * (chg_acc + neg_acc)
    return {
        "val_changed_acc": round(chg_acc, 2),
        "val_semantic_acc": round(100.0 * chg_sem_ok / max(1, chg_sem_n), 2),
        "val_lowlevel_acc": round(100.0 * chg_low_ok / max(1, chg_low_n), 2),
        "val_neg_acc": round(neg_acc, 2),
        "val_balanced_acc": round(bal_acc, 2),
    }


def evaluate_locked_test_and_subtlebench(
    exp_name: str,
    family: str,
    model,
    processor,
    prober,
    vit_tau: vit_probing.ViTNullThresholds | None,
    test_items: list[dataset_io.DiffItem],
    choice_token_ids: dict[str, int],
    max_pixels: int,
    eval_plus_roi: bool = False,
    fresh_overwrite: bool = True,
    max_subtle_items: int = 0,
    seed: int = 42,
) -> dict:
    """Run locked evaluation ONCE across VDiff Held-Out Test, 4 Stratified Controls, and SubtleBench-400."""
    model.eval()
    n_ctrl_per_cat = 12 if max_subtle_items == 0 else 1
    n_sem_per_cat = 14 if max_subtle_items == 0 else 1
    ctrl_base = run_benchmark.select_stratified_items(test_items, per_cat=n_ctrl_per_cat, seed=seed + 88)
    sem_base = [
        it for it in run_benchmark.select_stratified_items(test_items, per_cat=n_sem_per_cat, seed=seed + 99) if it.group == "semantic"
    ]

    tn_suite = [dataset_io.make_true_negative(it) for it in ctrl_base]
    jneg_suite = [dataset_io.make_jitter_negative(it) for it in ctrl_base]
    ood_geom_neg = [splits_and_ood.make_ood_geom_negative(it) for it in ctrl_base]
    ood_iso_neg = [splits_and_ood.make_ood_sensor_negative(it) for it in ctrl_base]
    ood_geom_chg = [splits_and_ood.make_ood_geom_changed(it) for it in sem_base]

    all_vdiff_eval = test_items + tn_suite + jneg_suite + ood_geom_neg + ood_iso_neg + ood_geom_chg
    arms = [exp_name]
    if eval_plus_roi:
        arms.append(f"{exp_name}_Plus_EarlyROI")

    out_jsonl = env_config.RUNS_DIR / f"{exp_name}_eval.jsonl"
    if fresh_overwrite and out_jsonl.exists():
        out_jsonl.unlink()

    done_keys: set[str] = set()
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_keys.add(f"{r['suite']}::{r['method']}::{r['id']}")

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for it in all_vdiff_eval:
            pending = [a for a in arms if f"{it.suite}::{a}::{it.id}" not in done_keys]
            if not pending:
                continue
            im1, im2 = it.ensure_decoded()
            vit_res = None
            if any(a.endswith("_Plus_EarlyROI") for a in pending):
                assert prober is not None and vit_tau is not None
                vit_res = prober.probe_pair(im1, im2)

            for a in pending:
                t0 = time.perf_counter()
                roi_box = None
                if a.endswith("_Plus_EarlyROI") and vit_res is not None and vit_tau is not None:
                    if (
                        vit_res.early_roi_peak_score > vit_tau.tau_vit_roi_peak_floor
                        and vit_res.early_conc_ratio > vit_tau.tau_early_conc
                    ):
                        roi_box = vit_res.early_roi_box_frac
                msgs = build_clean_pair_messages(it, max_pixels=max_pixels, use_early_roi_box=roi_box)
                pred, probs = predict_choice_fast(family, model, processor, msgs, choice_token_ids)
                rec = {
                    "id": it.id,
                    "suite": it.suite,
                    "category": it.category,
                    "group": it.group,
                    "method": a,
                    "ground_truth": it.ground_truth,
                    "no_diff_label": it.no_diff_label,
                    "pred": pred,
                    "correct": int(pred == it.ground_truth),
                    "picked_no_diff": int(pred == it.no_diff_label),
                    "intervened_roi": roi_box is not None,
                    "latency_sec": round(time.perf_counter() - t0, 4),
                    "probs": probs,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done_keys.add(f"{it.suite}::{a}::{it.id}")
            it.release_images()

        subtle_manifest = env_config.DATA_DIR / "vlm_subtlebench" / "manifest_400.jsonl"
        if subtle_manifest.exists():
            s_rows = [json.loads(l) for l in subtle_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
            if max_subtle_items > 0:
                s_rows = s_rows[:max_subtle_items]
            for row in s_rows:
                pending = [a for a in arms if f"subtlebench_400::{a}::{row['id']}" not in done_keys]
                if not pending:
                    continue
                with Image.open(row["image_1_path"]) as i1, Image.open(row["image_2_path"]) as i2:
                    im_a_raw, im_b_raw = i1.convert("RGB"), i2.convert("RGB")
                vit_res = None
                if any(a.endswith("_Plus_EarlyROI") for a in pending):
                    assert prober is not None and vit_tau is not None
                    vit_res = prober.probe_pair(im_a_raw, im_b_raw)

                valid_keys = tuple(sorted(row["choices"].keys()))
                sb_token_ids = {
                    k: processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in valid_keys
                }
                qblock = run_subtlebench.format_subtle_prompt(row["question"], row["choices"])

                for a in pending:
                    t0 = time.perf_counter()
                    im_a, im_b = align_and_cap_pair(im_a_raw, im_b_raw, max_pixels=max_pixels)
                    roi_fired = False
                    if (
                        a.endswith("_Plus_EarlyROI")
                        and vit_res is not None
                        and vit_tau is not None
                        and vit_res.early_roi_peak_score > vit_tau.tau_vit_roi_peak_floor
                        and vit_res.early_conc_ratio > vit_tau.tau_early_conc
                    ):
                        ca, cb = diff_signals.crop_fractional_pair(im_a_raw, im_b_raw, vit_res.early_roi_box_frac)
                        ca, cb = align_and_cap_pair(ca, cb, max_pixels=256 * 32 * 32)
                        roi_fired = True
                        content = [
                            {"type": "text", "text": "Full first image (Image 1) and full second image (Image 2):"},
                            {"type": "image", "image": im_a},
                            {"type": "image", "image": im_b},
                            {"type": "text", "text": "Synchronized zoomed crops of the localized changed region (Image 1 then Image 2):"},
                            {"type": "image", "image": ca},
                            {"type": "image", "image": cb},
                            {"type": "text", "text": "Compare the first image and the second image.\n" + qblock},
                        ]
                    else:
                        content = [
                            {"type": "image", "image": im_a},
                            {"type": "image", "image": im_b},
                            {"type": "text", "text": "Compare the first image and the second image.\n" + qblock},
                        ]
                    msgs = [{"role": "user", "content": content}]
                    pred, probs = predict_choice_fast(family, model, processor, msgs, sb_token_ids, valid_keys=valid_keys)
                    rec = {
                        "id": row["id"],
                        "suite": "subtlebench_400",
                        "domain": row["domain"],
                        "category": row["category"],
                        "group": row["domain"],
                        "method": a,
                        "ground_truth": row["ground_truth"],
                        "pred": pred,
                        "correct": int(pred == row["ground_truth"]),
                        "intervened_roi": roi_fired,
                        "latency_sec": round(time.perf_counter() - t0, 4),
                        "probs": probs,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done_keys.add(f"subtlebench_400::{a}::{row['id']}")

    records = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_sm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        by_sm[(r["suite"], r["method"])].append(r)

    pct = lambda lst: round(100.0 * sum(r["correct"] for r in lst) / len(lst), 2) if lst else None
    summary_arms: dict[str, dict] = {}
    for a in arms:
        off = by_sm[("vdiff_official", a)]
        sem = [r for r in off if r["group"] == "semantic"]
        low = [r for r in off if r["group"] == "low_level"]
        per_cat = {c: pct([r for r in off if r["category"] == c]) for c in sorted({r["category"] for r in off})}

        tn = by_sm[("true_negative", a)]
        jn = by_sm[("jitter_negative", a)]
        og = by_sm[("ood_geom_negative", a)]
        oi = by_sm[("ood_sensor_negative", a)]
        oc = by_sm[("ood_geom_changed", a)]
        sb = by_sm[("subtlebench_400", a)]
        sb_ci = run_subtlebench.bootstrap_ci([r["correct"] for r in sb]) if sb else []
        sb_dom = {d: pct([r for r in sb if r.get("domain") == d]) for d in sorted({r.get("domain", "") for r in sb if r.get("domain")})}

        off_acc = pct(off) or 0.0
        ood_neg_mean = round(0.5 * ((pct(og) or 0.0) + (pct(oi) or 0.0)), 2)
        summary_arms[a] = {
            "vdiff_test_all": off_acc,
            "vdiff_test_semantic": pct(sem),
            "vdiff_test_lowlevel": pct(low),
            "vdiff_test_per_category": per_cat,
            "true_neg_spec": pct(tn),
            "indist_jitter_neg_spec": pct(jn),
            "ood_geom_webp_neg_spec": pct(og),
            "ood_sensor_iso_neg_spec": pct(oi),
            "ood_neg_mean_spec": ood_neg_mean,
            "balanced_acc_vs_ood_neg": round(0.5 * (off_acc + ood_neg_mean), 2),
            "ood_geom_webp_changed_acc": pct(oc),
            "subtlebench_all_400_acc": pct(sb),
            "subtlebench_all_400_ci95": sb_ci,
            "subtlebench_per_domain": sb_dom,
            "mean_latency_ms": round(1000.0 * float(np.mean([r["latency_sec"] for r in off])), 1) if off else None,
        }
    return summary_arms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", type=str, required=True)
    ap.add_argument("--family", choices=["qwen3vl", "internvl"], required=True)
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--arch", choices=["frozen_b0", "lora_only", "late_delta", "early_bypass"], required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--d-hid", type=int, default=384)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--lr-adapter", type=float, default=2.5e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--max-pixels", type=int, default=576 * 32 * 32)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--eval-plus-roi", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--max-per-cat", type=int, default=0, help="0 = full split; >0 for stratified smoke test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env_config.set_seed(args.seed)
    if torch.cuda.is_available():
        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_vram_gib <= 10.0:
            torch.cuda.set_per_process_memory_fraction(0.90 if args.load_in_4bit else 0.82, device=0)
    t_global = time.time()

    split_manifest = splits_and_ood.load_locked_split()
    assert split_manifest.get("version") == "v2_perceptual_scene_disjoint"
    id_to_split = split_manifest["id_to_split"]
    all_items = list(dataset_io.iter_vdiff_shards(decode_images=False))
    train_changed = [it for it in all_items if id_to_split[it.id] == "train"]
    val_changed = [it for it in all_items if id_to_split[it.id] == "val"]
    test_items = [it for it in all_items if id_to_split[it.id] == "test"]

    if args.max_per_cat > 0:
        train_changed = run_benchmark.select_stratified_items(train_changed, per_cat=args.max_per_cat, seed=args.seed)
        val_changed = run_benchmark.select_stratified_items(val_changed, per_cat=max(2, args.max_per_cat // 2), seed=args.seed)
        test_items = run_benchmark.select_stratified_items(test_items, per_cat=max(2, args.max_per_cat), seed=args.seed)

    # Stratified validation negative set strictly from `val` single images (~25% no-diff prior)
    rng_val = np.random.default_rng(args.seed + 505)
    val_neg_src = run_benchmark.select_stratified_items(val_changed, per_cat=max(1, len(val_changed) // 30), seed=args.seed + 506)
    val_neg = [
        make_symmetric_train_negative(val_neg_src[i % len(val_neg_src)], rng_val, "identical" if i % 2 == 0 else "jitter")
        for i in range(max(4, len(val_changed) // 3))
    ]

    print(
        f"[{args.exp_name}] Family={args.family} | Arch={args.arch} | TrainChg={len(train_changed)} | Val={len(val_changed)}+{len(val_neg)} | LockedTest={len(test_items)}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_dir)
    load_kwargs: dict = {"dtype": torch.bfloat16, "device_map": "cuda", "use_kernels": False}
    if args.family == "qwen3vl":
        if args.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: "6600MiB", "cpu": "24GiB"}
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["visual"],
                llm_int8_enable_fp32_cpu_offload=True,
            )
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_dir, **load_kwargs)
        if args.load_in_4bit and hasattr(model, "lm_head"):
            import bitsandbytes as bnb

            old_head = model.lm_head
            if hasattr(old_head.weight, "quant_state"):
                w_cpu = bnb.functional.dequantize_4bit(old_head.weight.data, old_head.weight.quant_state).to(
                    "cpu", dtype=torch.bfloat16
                )
            else:
                w_cpu = old_head.weight.detach().to("cpu", dtype=torch.bfloat16)
            b_cpu = old_head.bias.detach().to("cpu", dtype=torch.bfloat16) if old_head.bias is not None else None

            class _CPULMHead(torch.nn.Module):
                def __init__(self, w: torch.Tensor, b: torch.Tensor | None) -> None:
                    super().__init__()
                    self.w = torch.nn.Parameter(w, requires_grad=False)
                    self.b = torch.nn.Parameter(b, requires_grad=False) if b is not None else None

                def forward(self, h: torch.Tensor) -> torch.Tensor:
                    out_cpu = F.linear(h.to("cpu", dtype=torch.bfloat16), self.w, self.b)
                    return out_cpu.to(h.device)

            model.lm_head = _CPULMHead(w_cpu, b_cpu)
            del old_head
            torch.cuda.empty_cache()
    else:
        model = AutoModelForImageTextToText.from_pretrained(args.model_dir, **load_kwargs)

    choice_token_ids = {
        k: processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in ("A", "B", "C", "D")
    }

    prober = None
    vit_tau = None
    if args.eval_plus_roi:
        calib_sub = run_benchmark.select_stratified_items(train_changed, per_cat=5, seed=args.seed + 77)
        calib_imgs = [it.ensure_decoded()[0] for it in calib_sub]
        prober = vit_probing.Qwen3VLViTProber(model, processor) if args.family == "qwen3vl" else internvl_adapter.InternVL35ViTProber(model, processor)
        vit_tau = vit_probing.calibrate_vit_null_thresholds(prober, calib_imgs[:36])
        for it in calib_sub:
            it.release_images()
        del calib_imgs

    if args.arch == "frozen_b0":
        test_summary = evaluate_locked_test_and_subtlebench(
            exp_name=args.exp_name,
            family=args.family,
            model=model,
            processor=processor,
            prober=prober,
            vit_tau=vit_tau,
            test_items=test_items,
            choice_token_ids=choice_token_ids,
            max_pixels=args.max_pixels,
            eval_plus_roi=args.eval_plus_roi,
            fresh_overwrite=True,
            seed=args.seed,
        )
        sum_path = env_config.AUDITS_DIR / f"{args.exp_name}_summary.json"
        sum_path.write_text(json.dumps({"exp_name": args.exp_name, "family": args.family, "arch": "frozen_b0", "locked_evaluation": test_summary}, indent=2), encoding="utf-8")
        print(json.dumps(test_summary, indent=2), flush=True)
        return

    n_lora_layers = neural_bypass.inject_llm_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    if args.family == "qwen3vl":
        neural_bypass.attach_qwen3vl_bypass(model, arch_mode=args.arch, d_hid=args.d_hid)
    else:
        neural_bypass.attach_internvl_bypass(model, arch_mode=args.arch, d_hid=args.d_hid)

    p_counts = neural_bypass.count_trainable_parameters(model)
    print(f"[Params (100% FP32 master)] Replaced {n_lora_layers} linear layers | {p_counts}", flush=True)

    ckpt_dir = env_config.RESULTS_DIR / "checkpoints" / args.exp_name
    best_ckpt = ckpt_dir / "best.pt"
    train_history: list[dict] = []
    start_ep = 1
    resumed_after_all_epochs = False

    if not args.eval_only and ckpt_dir.exists():
        for k in range(1, args.epochs + 1):
            ep_p = ckpt_dir / f"epoch_{k}.pt"
            if ep_p.exists():
                m_ep = neural_bypass.load_trainable_checkpoint(model, ep_p)
                train_history.append(m_ep)
                start_ep = k + 1
            else:
                break
        if start_ep > 1:
            print(f"[Auto-Resume] Found completed epochs 1..{start_ep - 1} in {ckpt_dir}.", flush=True)
        if start_ep > args.epochs and best_ckpt.exists():
            resumed_after_all_epochs = True
            print(f"[Auto-Resume] All {args.epochs} epochs already finished -> resuming locked evaluation directly!", flush=True)

    if not args.eval_only and not resumed_after_all_epochs:
        lm = model.model.language_model
        if hasattr(lm, "gradient_checkpointing_enable"):
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(lm, "enable_input_require_grads"):
            lm.enable_input_require_grads()

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "cross_image_adapter" not in n]
        adap_params = [p for n, p in model.named_parameters() if p.requires_grad and "cross_image_adapter" in n]
        param_groups = [{"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01}]
        if adap_params:
            param_groups.append({"params": adap_params, "lr": args.lr_adapter, "weight_decay": 0.01})

        optimizer = torch.optim.AdamW(param_groups)
        n_neg_per_epoch = len(train_changed) // 3
        steps_per_epoch = len(train_changed) + n_neg_per_epoch
        opt_steps_per_ep = math.ceil(steps_per_epoch / args.grad_accum)
        total_opt_steps = max(1, math.ceil((steps_per_epoch * args.epochs) / args.grad_accum))
        warmup_steps = max(1, int(round(0.08 * total_opt_steps)))

        def lr_lambda(opt_step: int) -> float:
            if opt_step < warmup_steps:
                return float(opt_step + 1) / float(warmup_steps)
            prog = float(opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return max(0.08, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        for _ in range((start_ep - 1) * opt_steps_per_ep):
            scheduler.step()
        dev = next(model.parameters()).device
        best_bal = max([float(h.get("val_balanced_acc", -1.0)) for h in train_history], default=-1.0)

        for ep in range(start_ep, args.epochs + 1):
            t_ep = time.time()
            model.train()
            rng_ep = np.random.default_rng(args.seed + ep * 1009)

            # Symmetric nuisance augmentation on 33% of changed items so `camera jitter != no_diff`!
            chg_perm = rng_ep.permutation(len(train_changed))
            n_jit_chg = len(train_changed) // 3
            jit_chg_idx = set(chg_perm[:n_jit_chg].tolist())
            ep_changed = [
                make_symmetric_train_changed_jitter(train_changed[i], rng_ep) if i in jit_chg_idx else train_changed[i]
                for i in range(len(train_changed))
            ]

            neg_src_idx = rng_ep.permutation(len(train_changed))[:n_neg_per_epoch]
            ep_negs = [
                make_symmetric_train_negative(
                    train_changed[int(idx)], rng_ep, "identical" if k % 2 == 0 else "jitter"
                )
                for k, idx in enumerate(neg_src_idx)
            ]
            epoch_pool = ep_changed + ep_negs
            order = rng_ep.permutation(len(epoch_pool))

            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            running_correct = 0

            for step_i, pool_idx in enumerate(order, start=1):
                it = epoch_pool[int(pool_idx)]
                msgs = build_clean_pair_messages(it, max_pixels=args.max_pixels)
                inputs = prepare_model_inputs(args.family, processor, msgs, dev, torch.bfloat16)

                out = model(**inputs, use_cache=False, logits_to_keep=1)
                last_logits = out.logits[:, -1, :].float()
                target_id = torch.tensor(
                    [choice_token_ids[it.ground_truth]], device=last_logits.device, dtype=torch.long
                )
                loss = F.cross_entropy(last_logits, target_id, label_smoothing=args.label_smoothing)
                (loss / args.grad_accum).backward()

                with torch.no_grad():
                    cand = torch.tensor([last_logits[0, choice_token_ids[k]].item() for k in ("A", "B", "C", "D")])
                    pred_k = ("A", "B", "C", "D")[int(torch.argmax(cand).item())]
                    running_correct += int(pred_k == it.ground_truth)
                    running_loss += float(loss.item())

                del out, last_logits, loss, inputs, msgs
                if it.suite == "vdiff_official":
                    it.release_images()

                if step_i % args.grad_accum == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step_i % 32 == 0:
                    torch.cuda.empty_cache()

                if step_i % 200 == 0 or step_i == len(order):
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    print(
                        f"  [Ep {ep}/{args.epochs} | {step_i}/{len(order)}] loss={running_loss/step_i:.4f} "
                        f"train_acc={100.0*running_correct/step_i:.2f}% | VRAM={peak_gb:.2f}GiB | {(time.time()-t_ep)/60:.1f}m",
                        flush=True,
                    )

            del ep_changed, ep_negs, epoch_pool
            torch.cuda.empty_cache()

            val_metrics = evaluate_val_balanced(
                args.family, model, processor, val_changed, val_neg, choice_token_ids, args.max_pixels
            )
            ep_rec = {
                "epoch": ep,
                "train_loss": round(running_loss / len(order), 4),
                "train_acc": round(100.0 * running_correct / len(order), 2),
                **val_metrics,
                "elapsed_min": round((time.time() - t_ep) / 60.0, 2),
            }
            if hasattr(model.model, "cross_image_adapter") and model.model.cross_image_adapter is not None:
                ad = model.model.cross_image_adapter
                ep_rec["gate_local_tanh"] = round(float(torch.tanh(ad.gate_local).item()), 5)
                ep_rec["gate_global_tanh"] = round(float(torch.tanh(ad.gate_global).item()), 5)
            train_history.append(ep_rec)
            print(f"[Val Ep {ep}] {ep_rec}", flush=True)

            neural_bypass.save_trainable_checkpoint(model, ckpt_dir / f"epoch_{ep}.pt", meta=ep_rec)
            if val_metrics["val_balanced_acc"] >= best_bal:
                best_bal = val_metrics["val_balanced_acc"]
                neural_bypass.save_trainable_checkpoint(model, best_ckpt, meta=ep_rec)
                print(f"  -> New best Val Balanced Acc: {best_bal:.2f}% saved to {best_ckpt}", flush=True)

    assert best_ckpt.exists(), f"Missing best checkpoint at {best_ckpt}"
    best_meta = neural_bypass.load_trainable_checkpoint(model, best_ckpt)
    print(f"\n[Eval] Loaded best val checkpoint ({best_meta}) -> running locked Held-Out Test + OOD + SubtleBench-400...", flush=True)

    test_summary = evaluate_locked_test_and_subtlebench(
        exp_name=args.exp_name,
        family=args.family,
        model=model,
        processor=processor,
        prober=prober,
        vit_tau=vit_tau,
        test_items=test_items,
        choice_token_ids=choice_token_ids,
        max_pixels=args.max_pixels,
        eval_plus_roi=args.eval_plus_roi,
        fresh_overwrite=(not args.eval_only and not resumed_after_all_epochs),
        max_subtle_items=(8 if args.max_per_cat > 0 else 0),
        seed=args.seed,
    )

    final_doc = {
        "exp_name": args.exp_name,
        "family": args.family,
        "arch": args.arch,
        "split_version": split_manifest["version"],
        "param_counts": p_counts,
        "best_val_checkpoint_meta": best_meta,
        "train_history": train_history,
        "locked_evaluation": test_summary,
        "total_wall_minutes": round((time.time() - t_global) / 60.0, 2),
    }
    sum_path = env_config.AUDITS_DIR / f"{args.exp_name}_summary.json"
    sum_path.write_text(json.dumps(final_doc, indent=2), encoding="utf-8")
    print(f"\n=== LOCKED EVALUATION SUMMARY ({args.exp_name}) ===")
    print(json.dumps(test_summary, indent=2), flush=True)
    print(f"Saved -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
