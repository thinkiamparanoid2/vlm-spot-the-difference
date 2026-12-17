"""Crash-safe, resumable benchmark & white-box ViT probing runner for vlm-spot-the-difference."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

import dataset_io  # noqa: E402
import diff_signals  # noqa: E402
import vit_probing  # noqa: E402

ALL_METHODS = [
    "B_text",
    "B0",
    "B1_pixel_roi",
    "B1_pixel_roi_gated",
    "B2_vit_roi",
    "B2_early_vit_roi",
    "B3a_patch1to1_only",
    "B3b_visual_diff_card",
    "B3_lowlevel",
    "DeltaGate",
    "DeltaGate_v2",
    "DeltaGate_v2_SymGate",
    "DeltaGate_v3_Joint",
]

_CHOICE_EXACT_RE = re.compile(r"^\s*([ABCD])[\.\)\]:]?\s*$", re.IGNORECASE)


def parse_choice(raw_text: str) -> str:
    s = raw_text.strip()
    m = _CHOICE_EXACT_RE.match(s)
    if m:
        return m.group(1).upper()
    # Unambiguous single-choice mention (e.g. "Answer: C.") -> valid; "A or B" -> INVALID
    letters = re.findall(r"\b([ABCD])\b", s.upper())
    if len(set(letters)) == 1:
        return letters[0]
    return "INVALID"


def format_options_block(choices: dict[str, str]) -> str:
    return (
        f"Options:\n"
        f"A. {choices['A']}\n"
        f"B. {choices['B']}\n"
        f"C. {choices['C']}\n"
        f"D. {choices['D']}\n"
        f"Answer ONLY one of the choice labels (e.g. 'A.') without other text:"
    )


def cap_image_pixels(im: Image.Image, max_pixels: int) -> Image.Image:
    w, h = im.size
    if w * h <= max_pixels:
        return im
    scale = (max_pixels / float(w * h)) ** 0.5
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return im.resize((nw, nh), Image.Resampling.BICUBIC)


def build_messages_for_method(
    method: str,
    item: dataset_io.DiffItem,
    ll_sig: diff_signals.LowLevelSignals | None,
    ll_tau: diff_signals.NullThresholds | None,
    vit_res: vit_probing.ViTProbeResult | None,
    vit_tau: vit_probing.ViTNullThresholds | None,
    full_max_pixels: int = 576 * 32 * 32,
    crop_max_pixels: int = 256 * 32 * 32,
) -> tuple[list[dict], dict]:
    """Construct chat message payload + diagnostic intervention metadata."""
    opts = format_options_block(item.choices)
    meta: dict = {"intervened_roi": False, "intervened_lowlevel": False}

    if method == "B_text":
        text = (
            "Choose the option that correctly describes a real difference between image A and image B.\n"
            + opts
        )
        return [{"role": "user", "content": [{"type": "text", "text": text}]}], meta

    assert item.image_1 is not None and item.image_2 is not None
    im_a = cap_image_pixels(item.image_1, full_max_pixels)
    im_b = cap_image_pixels(item.image_2, full_max_pixels)

    if method == "B0":
        # Exact Appendix B official VDiff-Bench evaluation prompt
        content = [
            {"type": "image", "image": im_a},
            {"type": "image", "image": im_b},
            {
                "type": "text",
                "text": (
                    "You are given image A and image B. Choose the option that correctly describes "
                    "a real difference between image A and image B.\n" + opts
                ),
            },
        ]
        return [{"role": "user", "content": content}], meta

    assert ll_sig is not None and ll_tau is not None

    if method in ("B1_pixel_roi", "B1_pixel_roi_gated"):
        # Uncalibrated (B1_pixel_roi) vs Fair Zero-Leakage Null-Gated (B1_pixel_roi_gated) OpenCV |I_A - I_B| ROI zoom
        if method == "B1_pixel_roi_gated" and ll_sig.peak_window_pixel_diff <= ll_tau.tau_pixel_peak:
            return build_messages_for_method(
                "B0", item, ll_sig, ll_tau, vit_res, vit_tau, full_max_pixels, crop_max_pixels
            )
        ca, cb = diff_signals.crop_fractional_pair(item.image_1, item.image_2, ll_sig.pixel_roi_box_frac)
        ca, cb = cap_image_pixels(ca, crop_max_pixels), cap_image_pixels(cb, crop_max_pixels)
        meta["intervened_roi"] = True
        meta["roi_box"] = list(ll_sig.pixel_roi_box_frac)
        content = [
            {"type": "text", "text": "Full image A and full image B:"},
            {"type": "image", "image": im_a},
            {"type": "image", "image": im_b},
            {"type": "text", "text": "Synchronized zoomed crops from the highest pixel-difference region of A and B:"},
            {"type": "image", "image": ca},
            {"type": "image", "image": cb},
            {
                "type": "text",
                "text": (
                    "You are given image A and image B. Choose the option that correctly describes "
                    "a real difference between image A and image B.\n" + opts
                ),
            },
        ]
        return [{"role": "user", "content": content}], meta

    assert vit_res is not None and vit_tau is not None

    use_vit_roi = False
    use_early_roi = False
    use_lowlevel = False
    use_visual_card = False
    use_sym_identity_gate = False
    include_ll_text = True
    ll_note = diff_signals.format_low_level_diagnostic(ll_sig, ll_tau)

    # Legacy Mid-ViT (Blocks 8-15) gate
    mid_vit_roi_fires = (
        vit_res.vit_roi_peak_score > vit_tau.tau_vit_roi_peak_floor
        and vit_res.vit_concentration_ratio > vit_tau.tau_vit_conc
    )
    # Early-ViT (Blocks 1-6) crisp adaptive ROI gate (AUC=0.8933 vs 2px jitter)
    early_vit_roi_fires = (
        vit_res.early_roi_peak_score > vit_tau.tau_vit_roi_peak_floor
        and vit_res.early_conc_ratio > vit_tau.tau_early_conc
    )
    # Invariance-collapse regime: low-level sensor fires while deep post-merger tokens did NOT see a big localized/macro semantic shift
    mid_lowlevel_fires = (
        (ll_note is not None)
        and (not mid_vit_roi_fires)
        and (vit_res.deep_merger_top5_dist < vit_tau.tau_deep_semantic_high)
    )
    v2_lowlevel_fires = (
        (ll_note is not None)
        and (not early_vit_roi_fires)
        and (vit_res.deep_merger_top5_dist < vit_tau.tau_deep_semantic_high)
    )
    v3_joint_lowlevel_fires = (
        (ll_note is not None)
        and (vit_res.deep_merger_top5_dist < vit_tau.tau_deep_semantic_high)
    )

    if method == "B2_vit_roi":
        use_vit_roi = mid_vit_roi_fires
    elif method == "B2_early_vit_roi":
        use_vit_roi = early_vit_roi_fires
        use_early_roi = True
    elif method == "B3a_patch1to1_only":
        use_lowlevel = mid_lowlevel_fires
        include_ll_text = False
    elif method == "B3b_visual_diff_card":
        use_visual_card = v2_lowlevel_fires
    elif method == "B3_lowlevel":
        use_lowlevel = mid_lowlevel_fires
    elif method == "DeltaGate":
        use_vit_roi = mid_vit_roi_fires
        use_lowlevel = mid_lowlevel_fires
    elif method == "DeltaGate_v2":
        use_vit_roi = early_vit_roi_fires
        use_early_roi = True
        use_lowlevel = v2_lowlevel_fires
    elif method == "DeltaGate_v2_SymGate":
        use_vit_roi = early_vit_roi_fires
        use_early_roi = True
        use_lowlevel = v2_lowlevel_fires
        use_sym_identity_gate = True
    elif method == "DeltaGate_v3_Joint":
        use_vit_roi = early_vit_roi_fires
        use_early_roi = True
        use_lowlevel = v3_joint_lowlevel_fires
        use_sym_identity_gate = True
    else:
        raise ValueError(f"Unknown method: {method}")

    # Gate 0: Neither branch cleared calibrated null thresholds
    if not use_vit_roi and not use_lowlevel and not use_visual_card:
        # Optional Symmetric Gate-0 Identity Verification (DeltaGate_v2_SymGate ONLY):
        # Fires strictly when Early-ViT top-5% distance AND all physical sensors sit below calibrated benign jitter floor
        if (
            use_sym_identity_gate
            and (ll_note is None)
            and (vit_res.early_top5_dist <= vit_tau.tau_early_top5_identity)
        ):
            meta["intervened_identity_gate"] = True
            content = [
                {"type": "image", "image": im_a},
                {"type": "image", "image": im_b},
                {
                    "type": "text",
                    "text": (
                        "You are given image A and image B.\n"
                        "Pre-compression inspection detected no localized structural change or global color/lighting/texture shift "
                        "above normal camera/compression noise. Verify carefully whether the two images are unchanged before selecting a difference.\n"
                        "Choose the option that correctly describes a real difference between image A and image B.\n"
                        + opts
                    ),
                },
            ]
            return [{"role": "user", "content": content}], meta
        return build_messages_for_method(
            "B0", item, ll_sig, ll_tau, vit_res, vit_tau, full_max_pixels, crop_max_pixels
        )

    content: list[dict] = [
        {"type": "text", "text": "Full image A and full image B:"},
        {"type": "image", "image": im_a},
        {"type": "image", "image": im_b},
    ]

    if use_vit_roi:
        box = vit_res.early_roi_box_frac if use_early_roi else vit_res.vit_roi_box_frac
        ca, cb = diff_signals.crop_fractional_pair(item.image_1, item.image_2, box)
        ca, cb = cap_image_pixels(ca, crop_max_pixels), cap_image_pixels(cb, crop_max_pixels)
        meta["intervened_roi"] = True
        meta["roi_box"] = list(box)
        content.extend(
            [
                {"type": "text", "text": "Synchronized zoomed crops of the candidate changed region (A then B):"},
                {"type": "image", "image": ca},
                {"type": "image", "image": cb},
            ]
        )

    if use_visual_card:
        card = diff_signals.make_visual_diff_card(item.image_1, item.image_2, panel_size=256)
        meta["intervened_lowlevel"] = True
        content.extend(
            [
                {
                    "type": "text",
                    "text": (
                        "Amplified visual differential card (left: 5x signed RGB difference B minus A where mid-gray means unchanged; "
                        "right: high-frequency sharpness/noise difference where bright means sharper/noisier in B and dark means smoother in B):"
                    ),
                },
                {"type": "image", "image": card},
            ]
        )

    extra_note = ""
    if use_lowlevel and ll_note is not None:
        da, db = diff_signals.crop_native_1to1_pair(
            item.image_1, item.image_2, ll_sig.detail_patch_box_frac, patch_px=256
        )
        meta["intervened_lowlevel"] = True
        if include_ll_text:
            meta["lowlevel_note"] = ll_note
        if not use_vit_roi:
            content.extend(
                [
                    {"type": "text", "text": "1:1 native-pixel detail patches (A then B, un-downsampled):"},
                    {"type": "image", "image": da},
                    {"type": "image", "image": db},
                ]
            )
        if include_ll_text:
            extra_note = f"\n{ll_note}\n"

    content.append(
        {
            "type": "text",
            "text": (
                "You are given image A and image B."
                + extra_note
                + "Choose the option that correctly describes a real difference between image A and image B.\n"
                + opts
            ),
        }
    )
    return [{"role": "user", "content": content}], meta


@torch.inference_mode()
def run_single_vlm_choice(model, processor, messages: list[dict], choice_token_ids: dict[str, int]) -> tuple[str, str, dict[str, float]]:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [
        part["image"]
        for msg in messages
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image"
    ]
    if images:
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=4,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
    )
    gen_ids = out.sequences[:, inputs["input_ids"].shape[1] :]
    raw_ans = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    pred = parse_choice(raw_ans)

    # Extract calibrated softmax probabilities over A/B/C/D at first generated token
    first_logits = out.scores[0][0].float()
    abcd_logits = torch.tensor([first_logits[choice_token_ids[k]].item() for k in ("A", "B", "C", "D")])
    abcd_probs = torch.softmax(abcd_logits, dim=0).tolist()
    prob_map = {k: round(float(p), 5) for k, p in zip(("A", "B", "C", "D"), abcd_probs)}
    return pred, raw_ans, prob_map


def pair_clustered_bootstrap_ci(records: list[dict], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not records:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    clusters: dict[str, list[int]] = {}
    for r in records:
        clusters.setdefault(r["pair_hash"], []).append(int(r["correct"]))
    keys = list(clusters.keys())
    vals = [clusters[k] for k in keys]
    n_c = len(vals)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        tot_corr = 0
        tot_n = 0
        for i in idx:
            v = vals[i]
            tot_corr += sum(v)
            tot_n += len(v)
        means[b] = 100.0 * tot_corr / max(1, tot_n)
    return (round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2))


def summarize_jsonl(jsonl_path: Path) -> dict:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_suite_method: dict[str, list[dict]] = {}
    for r in rows:
        key = f"{r['suite']}::{r['method']}"
        by_suite_method.setdefault(key, []).append(r)

    summary: dict = {}
    for key, recs in sorted(by_suite_method.items()):
        n = len(recs)
        acc = 100.0 * sum(r["correct"] for r in recs) / n
        nodiff_rate = 100.0 * sum(r["picked_no_diff"] for r in recs) / n
        invalid_rate = 100.0 * sum(r["pred"] == "INVALID" for r in recs) / n
        ci_lo, ci_hi = pair_clustered_bootstrap_ci(recs)

        by_cat: dict[str, list[int]] = {}
        by_grp: dict[str, list[int]] = {}
        for r in recs:
            by_cat.setdefault(r["category"], []).append(int(r["correct"]))
            by_grp.setdefault(r["group"], []).append(int(r["correct"]))

        cat_acc = {c: round(100.0 * sum(v) / len(v), 2) for c, v in sorted(by_cat.items())}
        grp_micro = {g: round(100.0 * sum(v) / len(v), 2) for g, v in sorted(by_grp.items())}
        sem_cats = [v for c, v in cat_acc.items() if c in dataset_io.SEMANTIC_CATEGORIES]
        low_cats = [v for c, v in cat_acc.items() if c in dataset_io.LOW_LEVEL_CATEGORIES]

        summary[key] = {
            "n": n,
            "accuracy": round(acc, 2),
            "ci95_pair_clustered": [ci_lo, ci_hi],
            "semantic_micro": grp_micro.get("semantic"),
            "low_level_micro": grp_micro.get("low_level"),
            "semantic_cat_macro": round(float(np.mean(sem_cats)), 2) if sem_cats else None,
            "low_level_cat_macro": round(float(np.mean(low_cats)), 2) if low_cats else None,
            "picked_no_diff_pct": round(nodiff_rate, 2),
            "invalid_pct": round(invalid_rate, 2),
            "intervened_roi_pct": round(100.0 * sum(bool(r.get("intervened_roi")) for r in recs) / n, 2),
            "intervened_lowlevel_pct": round(100.0 * sum(bool(r.get("intervened_lowlevel")) for r in recs) / n, 2),
            "per_category_accuracy": cat_acc,
        }
    return summary


def plot_vit_probe(
    probe_records: list[dict],
    out_png: Path,
    out_json: Path,
    encoder_label: str = "Qwen3-VL Vision Stage (Blocks 0-23 + PatchMerger)",
    last_stage_label: str = "Merger",
    deepstack_stages: tuple[int, ...] = (5, 11, 17),
) -> None:
    has_centered = bool(probe_records and "layer_centered_cos_dist" in probe_records[0])
    by_group_mean: dict[str, list[list[float]]] = {}
    by_group_cen: dict[str, list[list[float]]] = {}
    by_group_conc: dict[str, list[list[float]]] = {}
    by_cat: dict[str, list[list[float]]] = {}
    for r in probe_records:
        grp = r["suite"] if r["suite"] != "vdiff_official" else r["group"]
        m_arr = np.asarray(r["layer_mean_cos_dist"], dtype=np.float64)
        t_arr = np.asarray(r["layer_top5_cos_dist"], dtype=np.float64)
        c_arr = (t_arr / np.maximum(m_arr, 1e-6)).tolist()
        by_group_mean.setdefault(grp, []).append(r["layer_mean_cos_dist"])
        if has_centered and "layer_centered_cos_dist" in r:
            by_group_cen.setdefault(grp, []).append(r["layer_centered_cos_dist"])
        by_group_conc.setdefault(grp, []).append(c_arr)
        if r["suite"] == "vdiff_official":
            by_cat.setdefault(r["category"], []).append(
                r["layer_centered_cos_dist"] if (has_centered and "layer_centered_cos_dist" in r) else r["layer_mean_cos_dist"]
            )

    n_stages = len(probe_records[0]["layer_mean_cos_dist"])
    n_blocks = n_stages - 1
    out_data = {
        "n_probed": len(probe_records),
        "stages": [f"blk_{i}" for i in range(n_blocks)] + ["post_merger"],
        "group_mean_curves": {
            k: [round(float(x), 6) for x in np.mean(np.asarray(v), axis=0)]
            for k, v in by_group_mean.items()
        },
        "group_centered_cos_curves": {
            k: [round(float(x), 6) for x in np.mean(np.asarray(v), axis=0)]
            for k, v in by_group_cen.items()
        },
        "group_top5_over_mean_curves": {
            k: [round(float(x), 4) for x in np.mean(np.asarray(v), axis=0)]
            for k, v in by_group_conc.items()
        },
        "category_mean_curves": {
            k: [round(float(x), 6) for x in np.mean(np.asarray(v), axis=0)]
            for k, v in by_cat.items()
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    primary_curves = out_data["group_centered_cos_curves"] if has_centered else out_data["group_mean_curves"]
    xs = np.arange(n_stages)
    xtick_pos = list(range(0, n_blocks, 3)) + [n_blocks]
    xtick_lbl = [f"B{i}" for i in range(0, n_blocks, 3)] + [last_stage_label]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=200)
    styles = {
        "semantic": ("Semantic Changes (6 cats)", "#1f77b4", "-"),
        "low_level": ("Low-Level Changes (4 cats)", "#d62728", "-"),
        "jitter_negative": ("Unchanged + 2px Jitter & JPEG q=85", "#555555", "--"),
    }
    for k, (label, color, ls) in styles.items():
        if k not in primary_curves:
            continue
        ax1.plot(
            xs,
            primary_curves[k],
            label=label,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            marker="o",
            markersize=3.2,
        )
        ax2.plot(
            xs,
            out_data["group_top5_over_mean_curves"][k],
            label=label,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            marker="o",
            markersize=3.2,
        )

    for ax in (ax1, ax2):
        for ds_idx in deepstack_stages:
            ax.axvline(ds_idx, color="#cccccc", linestyle=":", linewidth=1.0)
        ax.axvline(n_blocks, color="#333333", linestyle="--", linewidth=1.0)
        ax.set_xticks(xtick_pos)
        ax.set_xticklabels(xtick_lbl, fontsize=8.5)
        ax.set_xlabel(encoder_label)
        ax.grid(alpha=0.25)

    # Dynamically compute Early-ViT B1-B6 Semantic vs Jitter-Negative ROC-AUC
    auc_lbl = "Early-ViT B1-B6"
    sem_conc = [float(np.mean(r["layer_top5_cos_dist"][1:7]) / max(float(np.mean(r["layer_mean_cos_dist"][1:7])), 1e-6)) for r in probe_records if r["suite"] == "vdiff_official" and r["group"] == "semantic"]
    jit_conc = [float(np.mean(r["layer_top5_cos_dist"][1:7]) / max(float(np.mean(r["layer_mean_cos_dist"][1:7])), 1e-6)) for r in probe_records if r["suite"] == "jitter_negative"]
    if sem_conc and jit_conc:
        from sklearn.metrics import roc_auc_score
        early_auc = roc_auc_score([1] * len(sem_conc) + [0] * len(jit_conc), sem_conc + jit_conc)
        auc_lbl = f"Early-ViT B1-B6 (AUC={early_auc:.3f})"
        out_data["early_vit_b1_b6_sem_vs_jitter_auc"] = round(float(early_auc), 4)
        out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    ax2.axvspan(1, 6, color="#1f77b4", alpha=0.10, label=auc_lbl)

    ax1.set_ylabel("Centered Cross-Image Cosine Distance" if has_centered else "Raw Mean Cross-Image Cosine Distance")
    ax1.set_title(f"(a) Anisotropy-Free Signal: {last_stage_label} Low-Level Collapse" if has_centered else "(a) Global Signal Across ViT Stages")
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")

    ax2.set_ylabel("Spatial Concentration (Top-5% / Mean Distance)")
    ax2.set_title("(b) Local Signal: Early-ViT (B1-B6) Peak vs. Deep Attention Smearing")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def select_stratified_items(items: list[dataset_io.DiffItem], per_cat: int, seed: int = 42) -> list[dataset_io.DiffItem]:
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[dataset_io.DiffItem]] = {}
    for it in items:
        by_cat.setdefault(it.category, []).append(it)
    picked: list[dataset_io.DiffItem] = []
    for cat in sorted(by_cat.keys()):
        pool = by_cat[cat]
        if len(pool) <= per_cat:
            picked.extend(pool)
        else:
            idxs = sorted(rng.choice(len(pool), size=per_cat, replace=False).tolist())
            picked.extend(pool[i] for i in idxs)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--model-dir", type=str, default=str(env_config.MODELS_DIR / "Qwen3-VL-2B-Instruct"))
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--max-per-cat", type=int, default=0, help="0 = full VDiff-Bench (all 1,756 items); >0 = stratified per category")
    ap.add_argument("--neg-per-cat", type=int, default=15, help="True-negative & jitter-control items per category")
    ap.add_argument("--shards-glob", type=str, default="train-*.parquet")
    ap.add_argument("--load-in-4bit", action="store_true", help="Keep ViT in bfloat16 while loading LLM in 4-bit NF4")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env_config.set_seed(args.seed)
    t_start = time.time()

    shard_paths = sorted((env_config.VDIFF_DIR / "data").glob(args.shards_glob))
    print(f"[Init] Loading items (lazy image bytes) from {len(shard_paths)} parquet shard(s)...", flush=True)
    all_official = list(dataset_io.iter_vdiff_shards(shard_paths=shard_paths, decode_images=False))
    print(f"[Init] Indexed {len(all_official)} verified official VDiff-Bench questions.", flush=True)

    if args.max_per_cat > 0:
        official_eval = select_stratified_items(all_official, per_cat=args.max_per_cat, seed=args.seed)
    else:
        official_eval = all_official

    neg_base = select_stratified_items(all_official, per_cat=args.neg_per_cat, seed=args.seed + 100)
    tn_suite = [dataset_io.make_true_negative(it) for it in neg_base]
    jit_neg_suite = [dataset_io.make_jitter_negative(it) for it in neg_base]
    jit_chg_suite = [
        dataset_io.make_jitter_changed(it)
        for it in neg_base
        if it.group == "semantic"
    ]

    print(
        f"[Suites] official={len(official_eval)}, true_neg={len(tn_suite)}, "
        f"jitter_neg={len(jit_neg_suite)}, jitter_changed={len(jit_chg_suite)}",
        flush=True,
    )

    mode_str = "4-bit NF4 LLM + exact bfloat16 ViT" if args.load_in_4bit else "bfloat16"
    print(f"[Model] Loading {args.model_dir} ({mode_str}) on CUDA...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_dir)
    load_kwargs: dict = {
        "dtype": torch.bfloat16,
        "device_map": "cuda",
        "use_kernels": False,
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {0: "6500MiB", "cpu": "22GiB"}
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual"],
            llm_int8_enable_fp32_cpu_offload=True,
        )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir,
        **load_kwargs,
    )
    model.eval()
    choice_token_ids = {
        k: processor.tokenizer.encode(k, add_special_tokens=False)[0]
        for k in ("A", "B", "C", "D")
    }
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[Model] Ready on {model.device} (allocated VRAM: {vram_gb:.2f} GiB). Token IDs: {choice_token_ids}", flush=True)

    # Zero-leakage calibration on single images (image_1 only, zero ground_truth or image_2 exposure!)
    calib_items = select_stratified_items(all_official, per_cat=10, seed=args.seed + 999)
    calib_imgs = [it.ensure_decoded()[0] for it in calib_items]
    print(f"[Calib] Running zero-leakage null calibration on {len(calib_imgs)} single images...", flush=True)
    ll_tau = diff_signals.calibrate_null_thresholds(calib_imgs)
    prober = vit_probing.Qwen3VLViTProber(model, processor)
    vit_tau = vit_probing.calibrate_vit_null_thresholds(prober, calib_imgs[:40])
    for it in calib_items:
        it.release_images()
    del calib_imgs
    print(f"[Calib] LowLevel NullThresholds: {ll_tau}", flush=True)
    print(f"[Calib] ViT NullThresholds:      {vit_tau}", flush=True)

    run_jsonl = env_config.RUNS_DIR / f"{args.run_name}.jsonl"
    probe_jsonl = env_config.RUNS_DIR / f"{args.run_name}_vit_probe.jsonl"
    done_keys: set[str] = set()
    if run_jsonl.exists():
        for line in run_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add(f"{r['suite']}::{r['method']}::{r['id']}")
        print(f"[Resume] Found {len(done_keys)} completed sample-method evaluations in {run_jsonl.name}.", flush=True)

    probed_ids: set[str] = set()
    probe_records: list[dict] = []
    if probe_jsonl.exists():
        for line in probe_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)
                probed_ids.add(f"{pr['suite']}::{pr['id']}")
                probe_records.append(pr)

    all_eval_items = official_eval + tn_suite + jit_neg_suite + jit_chg_suite
    need_features = any(m not in ("B_text", "B0") for m in args.methods)

    with run_jsonl.open("a", encoding="utf-8") as fout, probe_jsonl.open("a", encoding="utf-8") as fprobe:
        for idx, item in enumerate(all_eval_items, start=1):
            pending_methods = [
                m for m in args.methods if f"{item.suite}::{m}::{item.id}" not in done_keys
            ]
            need_probe_log = f"{item.suite}::{item.id}" not in probed_ids
            if not pending_methods and not need_probe_log:
                continue

            item.ensure_decoded()
            ll_sig = None
            vit_res = None
            if (need_features and any(m != "B_text" for m in pending_methods)) or need_probe_log:
                assert item.image_1 is not None and item.image_2 is not None
                ll_sig = diff_signals.extract_low_level_signals(item.image_1, item.image_2)
                vit_res = prober.probe_pair(item.image_1, item.image_2)

                if need_probe_log:
                    pr_obj = {
                        "id": item.id,
                        "suite": item.suite,
                        "category": item.category,
                        "group": item.group,
                        "layer_mean_cos_dist": [round(x, 6) for x in vit_res.layer_mean_cos_dist],
                        "layer_top5_cos_dist": [round(x, 6) for x in vit_res.layer_top5_cos_dist],
                        "layer_centered_cos_dist": [round(x, 6) for x in vit_res.layer_centered_cos_dist],
                        "layer_anisotropy": [round(x, 4) for x in vit_res.layer_anisotropy],
                        "shallow_mean_dist": round(vit_res.shallow_mean_dist, 6),
                        "early_top5_dist": round(vit_res.early_top5_dist, 6),
                        "early_conc_ratio": round(vit_res.early_conc_ratio, 4),
                        "deep_merger_mean_dist": round(vit_res.deep_merger_mean_dist, 6),
                        "deep_merger_centered_dist": round(vit_res.deep_merger_centered_dist, 6),
                        "invariance_collapse_ratio": round(vit_res.invariance_collapse_ratio, 4),
                        "vit_roi_peak_score": round(vit_res.vit_roi_peak_score, 6),
                        "vit_concentration_ratio": round(vit_res.vit_concentration_ratio, 4),
                        "early_roi_peak_score": round(vit_res.early_roi_peak_score, 6),
                    }
                    fprobe.write(json.dumps(pr_obj) + "\n")
                    fprobe.flush()
                    probed_ids.add(f"{item.suite}::{item.id}")
                    probe_records.append(pr_obj)

            for m in pending_methods:
                t_m = time.time()
                msgs, meta = build_messages_for_method(
                    m, item, ll_sig, ll_tau, vit_res, vit_tau
                )
                pred, raw_ans, probs = run_single_vlm_choice(model, processor, msgs, choice_token_ids)
                rec = {
                    "id": item.id,
                    "pair_hash": item.pair_hash,
                    "suite": item.suite,
                    "category": item.category,
                    "group": item.group,
                    "method": m,
                    "ground_truth": item.ground_truth,
                    "no_diff_label": item.no_diff_label,
                    "pred": pred,
                    "raw_ans": raw_ans,
                    "correct": int(pred == item.ground_truth),
                    "picked_no_diff": int(pred == item.no_diff_label),
                    "probs": probs,
                    "latency_sec": round(time.time() - t_m, 3),
                    **meta,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done_keys.add(f"{item.suite}::{m}::{item.id}")

            item.release_images()

            if idx % 20 == 0 or idx == len(all_eval_items):
                torch.cuda.empty_cache()
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                elapsed_m = (time.time() - t_start) / 60.0
                print(
                    f"[Progress] {idx}/{len(all_eval_items)} items | elapsed={elapsed_m:.1f}m | peak_VRAM={peak_gb:.2f}GiB",
                    flush=True,
                )

    if probe_records:
        v_cfg = getattr(model.config, "vision_config", None)
        v_depth = int(getattr(v_cfg, "depth", len(probe_records[0]["layer_mean_cos_dist"]) - 1))
        ds_idxs = tuple(getattr(v_cfg, "deepstack_visual_indexes", (5, 11, 17)))
        plot_vit_probe(
            probe_records,
            out_png=env_config.FIGURES_DIR / f"{args.run_name}_vit_layer_survival.png",
            out_json=env_config.AUDITS_DIR / f"{args.run_name}_vit_layer_probe.json",
            encoder_label=f"Qwen3-VL Vision Stage (Blocks 0-{v_depth - 1} + PatchMerger)",
            deepstack_stages=ds_idxs,
        )

    summary = summarize_jsonl(run_jsonl)
    summary_path = env_config.AUDITS_DIR / f"{args.run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FINAL SUMMARY ({summary_path}) ===")
    for k, v in summary.items():
        print(
            f"  {k:38s} | N={v['n']:4d} | Acc={v['accuracy']:5.2f}% {v['ci95_pair_clustered']} "
            f"| Sem={str(v['semantic_micro']):>5s}% | Low={str(v['low_level_micro']):>5s}% "
            f"| NoDiffPick={v['picked_no_diff_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
