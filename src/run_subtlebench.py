"""Resumable multi-domain VLM-SubtleBench (KRAFTON, ICLR 2026) evaluator.

Tests zero-shot generalization of Early-ViT (B1-B6) adaptive ROI localization and DeltaGate_v2
on real-world industrial anomaly, aerial surveillance, natural, and synthetic subtle pairs
(zero programmatic noise/color filter shortcuts).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

import diff_signals  # noqa: E402
import run_benchmark  # noqa: E402
import vit_probing  # noqa: E402

SUBTLE_METHODS = [
    "B_text",
    "B0",
    "B1_pixel_roi",
    "B1_pixel_roi_gated",
    "B2_early_vit_roi",
    "DeltaGate_v2",
]


def parse_choice_general(raw_text: str, valid_keys: list[str]) -> str:
    s = raw_text.strip()
    pat = r"^\s*([" + "".join(valid_keys) + r"])[\.\)\]:]?\s*$"
    m = re.match(pat, s, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    letters = re.findall(r"\b([" + "".join(valid_keys) + r"])\b", s.upper())
    if len(set(letters)) == 1:
        return letters[0]
    return "INVALID"


def format_subtle_prompt(question: str, choices: dict[str, str]) -> str:
    keys = sorted(choices.keys())
    lines = [f"{k}. {choices[k]}" for k in keys]
    return (
        f"Question: {question}\n"
        f"Options:\n" + "\n".join(lines) + "\n"
        f"Answer ONLY one of the choice labels (e.g. 'A.') without other text:"
    )


def build_subtle_messages(
    method: str,
    row: dict,
    img_a: Image.Image,
    img_b: Image.Image,
    ll_sig: diff_signals.LowLevelSignals | None,
    ll_tau: diff_signals.NullThresholds | None,
    vit_res: vit_probing.ViTProbeResult | None,
    vit_tau: vit_probing.ViTNullThresholds | None,
    full_max_pixels: int = 576 * 32 * 32,
    crop_max_pixels: int = 256 * 32 * 32,
) -> tuple[list[dict], dict]:
    qblock = format_subtle_prompt(row["question"], row["choices"])
    meta: dict = {"intervened_roi": False, "intervened_lowlevel": False}

    if method == "B_text":
        return [{"role": "user", "content": [{"type": "text", "text": qblock}]}], meta

    im_a = run_benchmark.cap_image_pixels(img_a, full_max_pixels)
    im_b = run_benchmark.cap_image_pixels(img_b, full_max_pixels)

    if method == "B0":
        content = [
            {"type": "image", "image": im_a},
            {"type": "image", "image": im_b},
            {
                "type": "text",
                "text": "Compare the first image and the second image.\n" + qblock,
            },
        ]
        return [{"role": "user", "content": content}], meta

    assert ll_sig is not None and ll_tau is not None

    if method in ("B1_pixel_roi", "B1_pixel_roi_gated"):
        if method == "B1_pixel_roi_gated" and ll_sig.peak_window_pixel_diff <= ll_tau.tau_pixel_peak:
            return build_subtle_messages("B0", row, img_a, img_b, ll_sig, ll_tau, vit_res, vit_tau)
        ca, cb = diff_signals.crop_fractional_pair(img_a, img_b, ll_sig.pixel_roi_box_frac)
        ca, cb = run_benchmark.cap_image_pixels(ca, crop_max_pixels), run_benchmark.cap_image_pixels(cb, crop_max_pixels)
        meta["intervened_roi"] = True
        content = [
            {"type": "text", "text": "Full first image (Image 1) and full second image (Image 2):"},
            {"type": "image", "image": im_a},
            {"type": "image", "image": im_b},
            {"type": "text", "text": "Synchronized zoomed crops from the highest pixel-difference region (Image 1 then Image 2):"},
            {"type": "image", "image": ca},
            {"type": "image", "image": cb},
            {"type": "text", "text": "Compare the first image and the second image.\n" + qblock},
        ]
        return [{"role": "user", "content": content}], meta

    assert vit_res is not None and vit_tau is not None
    ll_note = diff_signals.format_low_level_diagnostic(ll_sig, ll_tau)

    early_roi_fires = (
        vit_res.early_roi_peak_score > vit_tau.tau_vit_roi_peak_floor
        and vit_res.early_conc_ratio > vit_tau.tau_early_conc
    )
    lowlevel_fires = (
        (ll_note is not None)
        and (not early_roi_fires)
        and (vit_res.deep_merger_top5_dist < vit_tau.tau_deep_semantic_high)
    )

    use_roi = early_roi_fires
    use_ll = lowlevel_fires if method == "DeltaGate_v2" else False

    if not use_roi and not use_ll:
        return build_subtle_messages("B0", row, img_a, img_b, ll_sig, ll_tau, vit_res, vit_tau)

    content: list[dict] = [
        {"type": "text", "text": "Full first image (Image 1) and full second image (Image 2):"},
        {"type": "image", "image": im_a},
        {"type": "image", "image": im_b},
    ]
    if use_roi:
        ca, cb = diff_signals.crop_fractional_pair(img_a, img_b, vit_res.early_roi_box_frac)
        ca, cb = run_benchmark.cap_image_pixels(ca, crop_max_pixels), run_benchmark.cap_image_pixels(cb, crop_max_pixels)
        meta["intervened_roi"] = True
        meta["roi_box"] = list(vit_res.early_roi_box_frac)
        content.extend(
            [
                {"type": "text", "text": "Synchronized zoomed crops of the localized changed region (Image 1 then Image 2):"},
                {"type": "image", "image": ca},
                {"type": "image", "image": cb},
            ]
        )
    extra = ""
    if use_ll and ll_note is not None:
        da, db = diff_signals.crop_native_1to1_pair(img_a, img_b, ll_sig.detail_patch_box_frac, patch_px=256)
        meta["intervened_lowlevel"] = True
        if not use_roi:
            content.extend(
                [
                    {"type": "text", "text": "1:1 native-pixel detail patches (Image 1 then Image 2):"},
                    {"type": "image", "image": da},
                    {"type": "image", "image": db},
                ]
            )
        extra = f"\n{ll_note.replace('image B', 'the second image')}\n"

    content.append(
        {"type": "text", "text": "Compare the first image and the second image." + extra + "\n" + qblock}
    )
    return [{"role": "user", "content": content}], meta


@torch.inference_mode()
def run_choice(model, processor, messages: list[dict], valid_keys: list[str]) -> tuple[str, str]:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [
        p["image"] for m in messages for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"
    ]
    if images:
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    out = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
    return parse_choice_general(raw, valid_keys), raw


def bootstrap_ci(vals: list[int], n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = 100.0 * arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="subtlebench_400_qwen3vl_2b")
    ap.add_argument("--manifest", type=str, default=str(env_config.DATA_DIR / "vlm_subtlebench" / "manifest_400.jsonl"))
    ap.add_argument("--model-dir", type=str, default=str(env_config.MODELS_DIR / "Qwen3-VL-2B-Instruct"))
    ap.add_argument("--methods", nargs="+", default=SUBTLE_METHODS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env_config.set_seed(args.seed)
    rows = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[SubtleBench] Loaded {len(rows)} multi-domain pairs from {args.manifest}.", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    ).eval()
    prober = vit_probing.Qwen3VLViTProber(model, processor)

    # Zero-leakage calibration strictly on single images (image_1 only!)
    calib_imgs = []
    for r in rows[:: max(1, len(rows) // 50)][:50]:
        with Image.open(r["image_1_path"]) as im:
            calib_imgs.append(im.convert("RGB"))
    ll_tau = diff_signals.calibrate_null_thresholds(calib_imgs)
    vit_tau = vit_probing.calibrate_vit_null_thresholds(prober, calib_imgs[:35])
    del calib_imgs
    print(f"[Calib] ll_tau={ll_tau}", flush=True)
    print(f"[Calib] vit_tau={vit_tau}", flush=True)

    run_jsonl = env_config.RUNS_DIR / f"{args.run_name}.jsonl"
    done_keys: set[str] = set()
    if run_jsonl.exists():
        for l in run_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_keys.add(f"{r['method']}::{r['id']}")
        print(f"[Resume] {len(done_keys)} evaluations already cached.", flush=True)

    t0 = time.time()
    with run_jsonl.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(rows, start=1):
            pending = [m for m in args.methods if f"{m}::{row['id']}" not in done_keys]
            if not pending:
                continue
            with Image.open(row["image_1_path"]) as i1, Image.open(row["image_2_path"]) as i2:
                im_a = i1.convert("RGB")
                im_b = i2.convert("RGB")

            ll_sig = diff_signals.extract_low_level_signals(im_a, im_b)
            vit_res = prober.probe_pair(im_a, im_b)
            valid_keys = sorted(row["choices"].keys())

            for m in pending:
                msgs, meta = build_subtle_messages(m, row, im_a, im_b, ll_sig, ll_tau, vit_res, vit_tau)
                pred, raw = run_choice(model, processor, msgs, valid_keys)
                rec = {
                    "id": row["id"],
                    "domain": row["domain"],
                    "category": row["category"],
                    "method": m,
                    "ground_truth": row["ground_truth"],
                    "pred": pred,
                    "raw_ans": raw,
                    "correct": int(pred == row["ground_truth"]),
                    **meta,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done_keys.add(f"{m}::{row['id']}")

            if idx % 25 == 0 or idx == len(rows):
                torch.cuda.empty_cache()
                print(
                    f"[SubtleBench Progress] {idx}/{len(rows)} | elapsed={(time.time()-t0)/60:.1f}m | peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB",
                    flush=True,
                )

    all_recs = [json.loads(l) for l in run_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_m: dict[str, list[dict]] = {}
    for r in all_recs:
        by_m.setdefault(r["method"], []).append(r)

    summary = {}
    print("\n=== VLM-SUBTLEBENCH SUMMARY ===")
    for m, recs in sorted(by_m.items()):
        corr = [r["correct"] for r in recs]
        acc = round(100.0 * sum(corr) / len(corr), 2)
        ci = bootstrap_ci(corr)
        by_dom: dict[str, list[int]] = {}
        by_cat: dict[str, list[int]] = {}
        for r in recs:
            by_dom.setdefault(r["domain"], []).append(r["correct"])
            by_cat.setdefault(r["category"], []).append(r["correct"])
        dom_acc = {d: round(100.0 * sum(v) / len(v), 2) for d, v in sorted(by_dom.items())}
        cat_acc = {c: round(100.0 * sum(v) / len(v), 2) for c, v in sorted(by_cat.items())}
        summary[m] = {
            "n": len(recs),
            "accuracy": acc,
            "ci95": ci,
            "intervened_roi_pct": round(100.0 * sum(bool(r.get("intervened_roi")) for r in recs) / len(recs), 2),
            "intervened_lowlevel_pct": round(100.0 * sum(bool(r.get("intervened_lowlevel")) for r in recs) / len(recs), 2),
            "per_domain_accuracy": dom_acc,
            "per_category_accuracy": cat_acc,
        }
        print(
            f"  {m:22s} | N={len(recs):3d} | Acc={acc:5.2f}% {ci} | ROI={summary[m]['intervened_roi_pct']:4.1f}% "
            f"| Ind={dom_acc.get('industrial')} Aer={dom_acc.get('aerial')} Nat={dom_acc.get('natural')} Syn={dom_acc.get('synthetic')}"
        )

    out_sum = env_config.AUDITS_DIR / f"{args.run_name}_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_sum}", flush=True)


if __name__ == "__main__":
    main()
