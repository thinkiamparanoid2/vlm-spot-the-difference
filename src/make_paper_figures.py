"""Publication-grade figure generator (100% CPU, zero hardcoded numbers — reads verbatim audits/JSONLs).

Generates:
  1. fig1_cross_arch_mechanistic.png  — 2x2 Qwen3-VL-ViT vs InternViT-300M anisotropy-free & concentration curves
  2. fig2_pareto_specificity_tradeoff.png — Official Accuracy vs True-Negative & 2px-Jitter Specificity Pareto frontier
  3. fig3_qualitative_examples.png    — 3 real VDiff-Bench failure->rescue cases + 1 honest SubtleBench quantity failure
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_io  # noqa: E402
import diff_signals  # noqa: E402
import env_config  # noqa: E402


def make_fig1_cross_arch() -> bool:
    qwen_full_p = env_config.AUDITS_DIR / "full_vdiff_v2_qwen3vl_2b_vit_layer_probe.json"
    qwen_p = qwen_full_p if qwen_full_p.exists() else (env_config.AUDITS_DIR / "v2_ablation_qwen3vl_2b_vit_layer_probe.json")
    qwen8_p = env_config.AUDITS_DIR / "vdiff_qwen3vl_8b_vit_layer_probe.json"
    ivl_p = env_config.AUDITS_DIR / "vdiff_internvl35_2b_vit_layer_probe.json"
    if not qwen_p.exists() or not ivl_p.exists():
        print("[Fig1] Waiting for probe JSONs...")
        return False

    q = json.loads(qwen_p.read_text(encoding="utf-8"))
    v = json.loads(ivl_p.read_text(encoding="utf-8"))

    styles = {
        "semantic": ("Semantic Changes (6 cats)", "#1f77b4", "-"),
        "low_level": ("Low-Level Changes (4 cats)", "#d62728", "-"),
        "jitter_negative": ("Unchanged + 2px Jitter & JPEG q=85", "#555555", "--"),
    }

    rows = [
        (q, "Qwen3-VL-2B (24-blk ViT + DeepStack [5,11,17] + PatchMerger, N=2,536)", "Merger", (5, 11, 17)),
    ]
    if qwen8_p.exists():
        q8 = json.loads(qwen8_p.read_text(encoding="utf-8"))
        rows.append((q8, "Qwen3-VL-8B (27-blk ViT + DeepStack [8,16,24] + PatchMerger, N=560)", "Merger", (8, 16, 24)))
    rows.append((v, "InternVL3.5-2B (24-blk InternViT-300M, No DeepStack + PixelShuffle/MLP, N=890)", "Proj", ()))

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.2, 4.15 * n_rows), dpi=220)
    panel_tags = [("(a)", "(b)"), ("(c)", "(d)"), ("(e)", "(f)")]

    for r_idx, (data, title_prefix, last_lbl, ds_stages) in enumerate(rows):
        ax1, ax2 = axes[r_idx]
        n_stages = len(data["stages"])
        n_blocks = n_stages - 1
        xs = np.arange(n_stages)
        xtick_pos = list(range(0, n_blocks, 3)) + [n_blocks]
        xtick_lbl = [f"B{i}" for i in range(0, n_blocks, 3)] + [last_lbl]
        for k, (lbl, col, ls) in styles.items():
            if k not in data["group_centered_cos_curves"]:
                continue
            ax1.plot(xs, data["group_centered_cos_curves"][k], label=lbl, color=col, linestyle=ls, linewidth=2.1, marker="o", markersize=2.8)
            ax2.plot(xs, data["group_top5_over_mean_curves"][k], label=lbl, color=col, linestyle=ls, linewidth=2.1, marker="o", markersize=2.8)

        for ax in (ax1, ax2):
            for ds in ds_stages:
                ax.axvline(ds, color="#cccccc", linestyle=":", linewidth=1.0)
            ax.axvline(n_blocks, color="#333333", linestyle="--", linewidth=1.0)
            ax.set_xticks(xtick_pos)
            ax.set_xticklabels(xtick_lbl, fontsize=8.5)
            ax.grid(alpha=0.25)

        auc_val = data.get("early_vit_b1_b6_sem_vs_jitter_auc")
        auc_txt = f"Early-ViT B1-B6 (AUC={auc_val:.3f})" if auc_val is not None else "Early-ViT B1-B6"
        ax2.axvspan(1, 6, color="#1f77b4", alpha=0.10, label=auc_txt)

        ax1.set_ylabel("Centered Cross-Image Cosine Dist.")
        ax1.set_title(f"{panel_tags[r_idx][0]} {title_prefix}\nGlobal Signal Survival (Anisotropy-Free)", fontsize=9.8)
        ax1.legend(frameon=True, fontsize=7.8, loc="upper left")

        ax2.set_ylabel("Spatial Concentration (Top-5% / Mean)")
        ax2.set_title(f"{panel_tags[r_idx][1]} {title_prefix}\nEarly-ViT Localization Peak vs. Deep Smearing", fontsize=9.8)
        ax2.legend(frameon=True, fontsize=7.8, loc="upper right")

    axes[-1, 0].set_xlabel("Vision Encoder Layer (ViT Blocks + 2x2 Spatial Projector)")
    axes[-1, 1].set_xlabel("Vision Encoder Layer (ViT Blocks + 2x2 Spatial Projector)")
    fig.tight_layout()
    out = env_config.FIGURES_DIR / "fig1_cross_arch_mechanistic.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[Fig1] Saved ({n_rows}x2) -> {out}")
    return True


def make_fig2_pareto() -> None:
    p_full_v2 = env_config.AUDITS_DIR / "full_vdiff_v2_qwen3vl_2b_summary.json"
    p_v2 = p_full_v2 if p_full_v2.exists() else (env_config.AUDITS_DIR / "v2_ablation_qwen3vl_2b_summary.json")
    p_v1 = env_config.AUDITS_DIR / "full_vdiff_qwen3vl_2b_summary.json"
    p_ivl = env_config.AUDITS_DIR / "vdiff_internvl35_2b_summary.json"
    s_v2 = json.loads(p_v2.read_text(encoding="utf-8"))
    s_v1 = json.loads(p_v1.read_text(encoding="utf-8"))
    is_full_merged = p_full_v2.exists()

    # Panel A: Qwen3-VL-2B V2 (N=500) + uncapped B1_pixel_roi from V1 full (clearly labeled!)
    # Panel B: InternVL3.5-2B (N=500) if finished, else Qwen3-VL-2B 2px-Jitter Specificity panel
    has_ivl = p_ivl.exists()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)

    def plot_panel(ax, summary: dict, arms: list[tuple[str, str, str, str, tuple[int, int]]], title: str, neg_suite: str, ylabel: str) -> None:
        # Draw iso-balanced-accuracy reference lines
        xs_ref = np.linspace(38, 76, 100)
        for bal in (50, 60, 70, 80):
            ys_ref = 2 * bal - xs_ref
            ax.plot(xs_ref, ys_ref, color="#e0e0e0", linestyle=":", linewidth=1.0, zorder=0)
            ax.text(74.8, 2 * bal - 74.8, f"Bal={bal}%", fontsize=7.5, color="#999999", ha="right", va="bottom")

        for arm_key, label, color, marker, offset in arms:
            off_k = f"vdiff_official::{arm_key}"
            neg_k = f"{neg_suite}::{arm_key}"
            if off_k not in summary or neg_k not in summary:
                continue
            x = summary[off_k]["accuracy"]
            y = summary[neg_k]["accuracy"]
            ax.scatter([x], [y], s=110, color=color, marker=marker, edgecolors="#222222", linewidth=0.9, zorder=4)
            ax.annotate(
                f"{label}\n({x:.1f}%, {y:.1f}%)",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.0,
                fontweight="bold" if "DeltaGate" in arm_key else "normal",
                color=color if color != "#7f7f7f" else "#333333",
                arrowprops={"arrowstyle": "-", "color": "#aaaaaa", "lw": 0.7},
            )
        ax.set_xlim(38, 76)
        ax.set_ylim(30, 98)
        ax.set_xlabel("Official VDiff-Bench Changed-Pair Accuracy (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.22)

    # Merge full V1 (B0, B1_pixel_roi, B2_vit_roi, B3a, B3_lowlevel, DeltaGate) + full V2 (all on exact same 2,536 pairs when full_vdiff_v2 exists!)
    merged_qwen = dict(s_v1)
    merged_qwen.update(s_v2)
    b1_lbl = "B1 OpenCV (Uncapped)" if is_full_merged else "B1 OpenCV* (Uncapped)"

    best_key = "DeltaGate_v3_Joint" if "vdiff_official::DeltaGate_v3_Joint" in merged_qwen else "DeltaGate_v2_SymGate"
    best_lbl = "DeltaGate (Parallel+SymGate)" if best_key == "DeltaGate_v3_Joint" else "DeltaGate v2 + SymGate"

    qwen_arms = [
        ("B0", "B0 Vanilla", "#555555", "o", (-18, -32)),
        ("B1_pixel_roi", b1_lbl, "#d62728", "X", (10, -22)),
        ("B1_pixel_roi_gated", "B1 OpenCV (Gated)", "#e377c2", "s", (-46, 26)),
        ("B2_early_vit_roi", "B2 Early-ViT Crop", "#1f77b4", "^", (6, 22)),
        ("B3b_visual_diff_card", "B3b Visual Diff Card", "#ff7f0e", "D", (10, -24)),
        ("DeltaGate_v2", "DeltaGate v2 (Excl.)", "#2ca02c", "P", (-78, -28)),
        (best_key, best_lbl, "#006400", "*", (-156, -4)),
    ]

    if has_ivl:
        s_ivl = json.loads(p_ivl.read_text(encoding="utf-8"))
        ivl_best_key = "DeltaGate_v3_Joint" if "vdiff_official::DeltaGate_v3_Joint" in s_ivl else "DeltaGate_v2_SymGate"
        ivl_best_lbl = "DeltaGate (Parallel+SymGate)" if ivl_best_key == "DeltaGate_v3_Joint" else "DeltaGate v2 + SymGate"
        ivl_arms = [
            ("B0", "B0 Vanilla", "#555555", "o", (-10, -40)),
            ("B1_pixel_roi", "B1 OpenCV (Uncapped)", "#d62728", "X", (12, -26)),
            ("B1_pixel_roi_gated", "B1 OpenCV (Gated)", "#e377c2", "s", (-16, 36)),
            ("B2_early_vit_roi", "B2 Early-ViT Crop", "#1f77b4", "^", (42, 16)),
            ("B3b_visual_diff_card", "B3b Visual Diff Card", "#ff7f0e", "D", (12, -22)),
            ("DeltaGate_v2", "DeltaGate v2 (Excl.)", "#2ca02c", "P", (-78, -28)),
            (ivl_best_key, ivl_best_lbl, "#006400", "*", (-158, -4)),
        ]
        plot_panel(axes[0], merged_qwen, qwen_arms, "(a) Qwen3-VL-2B: Accuracy vs. True-Negative Specificity", "true_negative", "True-Negative Specificity (Identical Pairs, %)")
        plot_panel(axes[1], s_ivl, ivl_arms, "(b) InternVL3.5-2B: Accuracy vs. True-Negative Specificity", "true_negative", "True-Negative Specificity (Identical Pairs, %)")
    else:
        plot_panel(axes[0], merged_qwen, qwen_arms, "(a) Qwen3-VL-2B: Official Acc vs. Identical-Pair Specificity", "true_negative", "True-Negative Specificity (I_A == I_A, %)")
        plot_panel(axes[1], merged_qwen, qwen_arms, "(b) Qwen3-VL-2B: Official Acc vs. 2px Camera-Jitter Specificity", "jitter_negative", "2px Jitter + JPEG Specificity (%)")

    fig.tight_layout()
    out = env_config.FIGURES_DIR / "fig2_pareto_specificity_tradeoff.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[Fig2] Saved -> {out}")


def make_fig3_qualitative() -> None:
    v2_recs = [json.loads(l) for l in (env_config.RUNS_DIR / "v2_ablation_qwen3vl_2b.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_sm: dict[tuple[str, str], dict[str, dict]] = {}
    for r in v2_recs:
        by_sm.setdefault((r["suite"], r["method"]), {})[r["id"]] = r

    # 1. Semantic rescue by B2_early_vit_roi (B0 wrong -> B2_early_vit_roi right, roi fired)
    sem_id = None
    for qid, r2 in by_sm[("vdiff_official", "B2_early_vit_roi")].items():
        r0 = by_sm[("vdiff_official", "B0")][qid]
        if r2["group"] == "semantic" and r2["category"] in ("ocr", "substitution and size", "appear / disappear") and r0["correct"] == 0 and r2["correct"] == 1 and r2.get("intervened_roi") and "roi_box" in r2:
            sem_id = qid
            break

    # 2. Low-level rescue by B3b_visual_diff_card + DeltaGate_v2 (B0 picked no_diff & wrong -> both right)
    low_id = None
    for qid, rdg in by_sm[("vdiff_official", "DeltaGate_v2")].items():
        r0 = by_sm[("vdiff_official", "B0")][qid]
        r3b = by_sm[("vdiff_official", "B3b_visual_diff_card")][qid]
        if rdg["group"] == "low_level" and r0["correct"] == 0 and r0["picked_no_diff"] == 1 and r3b["correct"] == 1 and rdg["correct"] == 1:
            low_id = qid
            break

    # 3. 2px-Jitter hallucination prevented by DeltaGate_v2_SymGate (B0 wrong -> SymGate right)
    jit_id = None
    for qid, rs in by_sm[("jitter_negative", "DeltaGate_v2_SymGate")].items():
        r0 = by_sm[("jitter_negative", "B0")][qid]
        if r0["correct"] == 0 and rs["correct"] == 1 and rs.get("intervened_identity_gate"):
            jit_id = qid
            break

    # 4. Honest failure mode from SubtleBench quantity (B0 right -> B2_early_vit_roi wrong, roi fired)
    sb_recs = [json.loads(l) for l in (env_config.RUNS_DIR / "subtlebench_400_qwen3vl_2b.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sb_b0 = {r["id"]: r for r in sb_recs if r["method"] == "B0"}
    sb_b2 = {r["id"]: r for r in sb_recs if r["method"] == "B2_early_vit_roi"}
    sb_manifest = {json.loads(l)["id"]: json.loads(l) for l in (env_config.DATA_DIR / "vlm_subtlebench" / "manifest_400.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    fail_id = None
    for qid, r2 in sb_b2.items():
        if r2["category"] == "quantity" and sb_b0[qid]["correct"] == 1 and r2["correct"] == 0 and r2.get("intervened_roi") and "roi_box" in r2:
            fail_id = qid
            break

    # Load only the 3 needed VDiff-Bench items lazily from parquet
    need_vdiff_base = {sem_id, low_id, jit_id.removeprefix("jitneg_") if jit_id else None}
    vdiff_items: dict[str, dataset_io.DiffItem] = {}
    for it in dataset_io.iter_vdiff_shards(decode_images=False):
        if it.id in need_vdiff_base:
            it.ensure_decoded()
            vdiff_items[it.id] = it
            if len(vdiff_items) == len([x for x in need_vdiff_base if x]):
                break

    fig, axes = plt.subplots(4, 3, figsize=(13.2, 13.4), dpi=180)

    def draw_box(ax, img: Image.Image, box_frac: list[float], color: str = "#ff2222") -> None:
        w, h = img.size
        x0, y0, x1, y1 = box_frac
        rect = patches.Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, linewidth=2.4, edgecolor=color, facecolor="none")
        ax.add_patch(rect)

    # Row 0: Semantic Rescue
    it_s = vdiff_items[sem_id]
    r0_s = by_sm[("vdiff_official", "B0")][sem_id]
    r2_s = by_sm[("vdiff_official", "B2_early_vit_roi")][sem_id]
    ca, cb = diff_signals.crop_fractional_pair(it_s.image_1, it_s.image_2, tuple(r2_s["roi_box"]))
    combo = Image.new("RGB", (512, 256))
    combo.paste(ca.resize((256, 256)), (0, 0))
    combo.paste(cb.resize((256, 256)), (256, 0))
    axes[0, 0].imshow(it_s.image_1); axes[0, 0].set_title(f"Case 1 ({it_s.category}): Image A", fontsize=9.5)
    axes[0, 1].imshow(it_s.image_2); draw_box(axes[0, 1], it_s.image_2, r2_s["roi_box"]); axes[0, 1].set_title("Image B + Early-ViT B1-B6 Adaptive Box", fontsize=9.5)
    axes[0, 2].imshow(combo)
    gt_txt = textwrap.shorten(it_s.choices[it_s.ground_truth], width=58)
    axes[0, 2].set_title(f"Zoomed Pair | B0={r0_s['pred']} (X) -> B2/DGv2={r2_s['pred']} (OK)\nGT ({it_s.ground_truth}): {gt_txt}", fontsize=8.5, color="#006400")

    # Row 1: Low-Level Rescue
    it_l = vdiff_items[low_id]
    r0_l = by_sm[("vdiff_official", "B0")][low_id]
    r3b_l = by_sm[("vdiff_official", "B3b_visual_diff_card")][low_id]
    rdg_l = by_sm[("vdiff_official", "DeltaGate_v2")][low_id]
    card = diff_signals.make_visual_diff_card(it_l.image_1, it_l.image_2, panel_size=256)
    axes[1, 0].imshow(it_l.image_1); axes[1, 0].set_title(f"Case 2 ({it_l.category}): Image A", fontsize=9.5)
    axes[1, 1].imshow(it_l.image_2); axes[1, 1].set_title("Image B (Imperceptible Post-Merger)", fontsize=9.5)
    axes[1, 2].imshow(card)
    gt_txt_l = textwrap.shorten(it_l.choices[it_l.ground_truth], width=58)
    axes[1, 2].set_title(f"Diff Card | B0={r0_l['pred']} (NoDiff X) -> B3b={r3b_l['pred']}, DGv2={rdg_l['pred']} (OK)\nGT ({it_l.ground_truth}): {gt_txt_l}", fontsize=8.5, color="#006400")

    # Row 2: 2px-Jitter Specificity Rescue
    base_j = vdiff_items[jit_id.removeprefix("jitneg_")]
    it_j = dataset_io.make_jitter_negative(base_j)
    r0_j = by_sm[("jitter_negative", "B0")][jit_id]
    rs_j = by_sm[("jitter_negative", "DeltaGate_v2_SymGate")][jit_id]
    card_j = diff_signals.make_visual_diff_card(it_j.image_1, it_j.image_2, panel_size=256)
    axes[2, 0].imshow(it_j.image_1); axes[2, 0].set_title(f"Case 3 (2px Jitter Control): Image A", fontsize=9.5)
    axes[2, 1].imshow(it_j.image_2); axes[2, 1].set_title("Image A + 2px Shift & JPEG q=85 (Unchanged)", fontsize=9.5)
    axes[2, 2].imshow(card_j)
    axes[2, 2].set_title(f"Benign Edge Jitter | B0={r0_j['pred']} (Hallucinated X)\nSymGate={rs_j['pred']} (NoDiff OK, GT={it_j.ground_truth})", fontsize=8.5, color="#006400")

    # Row 3: Honest Failure Mode (SubtleBench Multi-Object Quantity)
    row_f = sb_manifest[fail_id]
    im1_f = Image.open(row_f["image_1_path"]).convert("RGB")
    im2_f = Image.open(row_f["image_2_path"]).convert("RGB")
    r0_f = sb_b0[fail_id]
    r2_f = sb_b2[fail_id]
    caf, cbf = diff_signals.crop_fractional_pair(im1_f, im2_f, tuple(r2_f["roi_box"]))
    combo_f = Image.new("RGB", (512, 256))
    combo_f.paste(caf.resize((256, 256)), (0, 0))
    combo_f.paste(cbf.resize((256, 256)), (256, 0))
    axes[3, 0].imshow(im1_f); axes[3, 0].set_title(f"Case 4 (Failure Mode: SubtleBench {row_f['domain']}/{row_f['category']})", fontsize=9.0)
    axes[3, 1].imshow(im2_f); draw_box(axes[3, 1], im2_f, r2_f["roi_box"], color="#cc6600"); axes[3, 1].set_title("Single-ROI Focus Misses Global Count", fontsize=9.0)
    axes[3, 2].imshow(combo_f)
    q_short = textwrap.shorten(row_f["question"], width=55)
    axes[3, 2].set_title(f"Q: {q_short}\nB0={r0_f['pred']} (OK) -> B2_early={r2_f['pred']} (X, GT={row_f['ground_truth']})", fontsize=8.5, color="#aa2200")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    out = env_config.FIGURES_DIR / "fig3_qualitative_examples.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[Fig3] Saved -> {out} (ids: sem={sem_id}, low={low_id}, jit={jit_id}, fail={fail_id})")


if __name__ == "__main__":
    make_fig1_cross_arch()
    make_fig2_pareto()
    make_fig3_qualitative()
