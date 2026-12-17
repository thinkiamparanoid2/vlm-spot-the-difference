"""Deep diagnostic audit of full_vdiff_qwen3vl_2b logs + Block-23 anisotropy check."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_io  # noqa: E402
import env_config  # noqa: E402


def audit_saved_runs() -> None:
    root = env_config.RESULTS_DIR
    rows = [
        json.loads(l)
        for l in (root / "runs" / "full_vdiff_qwen3vl_2b.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    probes = [
        json.loads(l)
        for l in (root / "runs" / "full_vdiff_qwen3vl_2b_vit_probe.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_id_m = {(r["suite"], r["id"], r["method"]): r for r in rows}

    print("=== 1. CONDITIONAL LIFT WHEN EACH BRANCH ACTUALLY FIRES ===")
    for m, flag in [
        ("B2_vit_roi", "intervened_roi"),
        ("B3_lowlevel", "intervened_lowlevel"),
        ("B3a_patch1to1_only", "intervened_lowlevel"),
    ]:
        inter_ids = [
            r["id"]
            for r in rows
            if r["suite"] == "vdiff_official" and r["method"] == m and r.get(flag)
        ]
        b0_acc = 100.0 * np.mean([by_id_m[("vdiff_official", i, "B0")]["correct"] for i in inter_ids])
        m_acc = 100.0 * np.mean([by_id_m[("vdiff_official", i, m)]["correct"] for i in inter_ids])
        sem_ids = [i for i in inter_ids if by_id_m[("vdiff_official", i, "B0")]["group"] == "semantic"]
        low_ids = [i for i in inter_ids if by_id_m[("vdiff_official", i, "B0")]["group"] == "low_level"]
        b0_sem = 100.0 * np.mean([by_id_m[("vdiff_official", i, "B0")]["correct"] for i in sem_ids]) if sem_ids else 0.0
        m_sem = 100.0 * np.mean([by_id_m[("vdiff_official", i, m)]["correct"] for i in sem_ids]) if sem_ids else 0.0
        b0_low = 100.0 * np.mean([by_id_m[("vdiff_official", i, "B0")]["correct"] for i in low_ids]) if low_ids else 0.0
        m_low = 100.0 * np.mean([by_id_m[("vdiff_official", i, m)]["correct"] for i in low_ids]) if low_ids else 0.0
        print(
            f"  {m:20s} | fired={len(inter_ids):4d}/1756 ({100*len(inter_ids)/1756:5.1f}%) | "
            f"B0={b0_acc:5.2f}% -> {m}={m_acc:5.2f}% ({m_acc-b0_acc:+6.2f}) | "
            f"sem({len(sem_ids):3d}): {b0_sem:5.1f}->{m_sem:5.1f} ({m_sem-b0_sem:+5.1f}) | "
            f"low({len(low_ids):3d}): {b0_low:5.1f}->{m_low:5.1f} ({m_low-b0_low:+5.1f})"
        )

    print("\n=== 2. B2_vit_roi PER-CATEGORY FIRING & CONDITIONAL GAIN ===")
    by_cat: dict[str, dict[str, int]] = {}
    for r in rows:
        if r["suite"] == "vdiff_official" and r["method"] == "B2_vit_roi":
            c = r["category"]
            rec = by_cat.setdefault(c, {"n": 0, "fired": 0, "b0_f": 0, "b2_f": 0, "b0_all": 0})
            rec["n"] += 1
            rec["b0_all"] += by_id_m[("vdiff_official", r["id"], "B0")]["correct"]
            if r.get("intervened_roi"):
                rec["fired"] += 1
                rec["b0_f"] += by_id_m[("vdiff_official", r["id"], "B0")]["correct"]
                rec["b2_f"] += r["correct"]
    for c, v in sorted(by_cat.items()):
        fn = v["fired"]
        if fn > 0:
            b0c = 100.0 * v["b0_f"] / fn
            b2c = 100.0 * v["b2_f"] / fn
            print(f"  {c:30s} | fired={fn:3d}/{v['n']:3d} ({100*fn/v['n']:5.1f}%) | on-fired: B0={b0c:5.1f}% -> B2={b2c:5.1f}% ({b2c-b0c:+5.1f})")
        else:
            print(f"  {c:30s} | fired=  0/{v['n']:3d} (  0.0%)")

    print("\n=== 3. EARLY-ViT (B2-B7) vs MID-ViT (B8-B15) vs DEEP-ViT CONCENTRATION AUC ===")
    sem_p = [p for p in probes if p["suite"] == "vdiff_official" and p["group"] == "semantic"]
    low_p = [p for p in probes if p["suite"] == "vdiff_official" and p["group"] == "low_level"]
    jn_p = [p for p in probes if p["suite"] == "jitter_negative"]

    def conc_slice(p: dict, lo: int, hi: int) -> float:
        m = np.asarray(p["layer_mean_cos_dist"][lo:hi])
        t = np.asarray(p["layer_top5_cos_dist"][lo:hi])
        return float(np.mean(t / np.maximum(m, 1e-6)))

    for name, lo, hi in [
        ("Early B1-B6", 1, 7),
        ("Early B2-B7", 2, 8),
        ("Early B3-B8", 3, 9),
        ("Mid   B8-B15", 8, 16),
        ("Deep  B16-B22", 16, 23),
        ("PostMerger", 24, 25),
    ]:
        y = [1] * len(sem_p) + [0] * len(jn_p)
        s = [conc_slice(p, lo, hi) for p in sem_p] + [conc_slice(p, lo, hi) for p in jn_p]
        auc_jn = roc_auc_score(y, s)
        y2 = [1] * len(sem_p) + [0] * len(low_p)
        s2 = [conc_slice(p, lo, hi) for p in sem_p] + [conc_slice(p, lo, hi) for p in low_p]
        auc_low = roc_auc_score(y2, s2)
        q95_jn = float(np.quantile([conc_slice(p, lo, hi) for p in jn_p], 0.95))
        q98_jn = float(np.quantile([conc_slice(p, lo, hi) for p in jn_p], 0.98))
        rec5 = 100.0 * np.mean([conc_slice(p, lo, hi) > q95_jn for p in sem_p])
        rec2 = 100.0 * np.mean([conc_slice(p, lo, hi) > q98_jn for p in sem_p])
        print(
            f"  {name:14s} | AUC(Sem vs JitNeg)={auc_jn:.4f} | AUC(Sem vs LowLvl)={auc_low:.4f} | "
            f"SemRecall@5%FPR={rec5:5.1f}% (thr={q95_jn:.2f}) | @2%FPR={rec2:5.1f}% (thr={q98_jn:.2f})"
        )

    print("\n=== 4. TRUE-NEGATIVE & JITTER-NEGATIVE FALSE ALARM ERROR ANALYSIS (WHY B0 GETS 67% / 53%) ===")
    for suite in ("true_negative", "jitter_negative"):
        b0_rows = [r for r in rows if r["suite"] == suite and r["method"] == "B0"]
        wrong = [r for r in b0_rows if not r["correct"]]
        print(f"  {suite:16s}: B0 acc={100*np.mean([r['correct'] for r in b0_rows]):5.2f}% | wrong={len(wrong)}/{len(b0_rows)}")
        # Check probability mass on no_diff option even when wrong
        p_nd_wrong = [r["probs"][r["no_diff_label"]] for r in wrong]
        p_nd_right = [r["probs"][r["no_diff_label"]] for r in b0_rows if r["correct"]]
        print(f"    mean P(no_diff) when right={np.mean(p_nd_right):.3f}, when wrong={np.mean(p_nd_wrong):.3f}")

    # 5. Check separation of ALL Changed (1756) vs ALL Negative (300 TN + 300 JitterNeg) via zero-leakage scores
    print("\n=== 5. ZERO-LEAKAGE CHANGED vs UNCHANGED DETECTION SEPARABILITY ===")
    all_chg = [p for p in probes if p["suite"] == "vdiff_official"]
    all_tn = [p for p in probes if p["suite"] == "true_negative"]
    all_jn = [p for p in probes if p["suite"] == "jitter_negative"]
    for label, fn in [
        ("PostMerger mean dist", lambda p: p["deep_merger_mean_dist"]),
        ("PostMerger top5 dist", lambda p: p["layer_top5_cos_dist"][-1]),
        ("Early B2-B7 top5 dist", lambda p: float(np.mean(p["layer_top5_cos_dist"][2:8]))),
        ("Early B2-B7 mean dist", lambda p: float(np.mean(p["layer_mean_cos_dist"][2:8]))),
        ("Early B2-B7 conc", lambda p: conc_slice(p, 2, 8)),
    ]:
        auc_tn = roc_auc_score([1]*len(all_chg)+[0]*len(all_tn), [fn(p) for p in all_chg]+[fn(p) for p in all_tn])
        auc_jn = roc_auc_score([1]*len(all_chg)+[0]*len(all_jn), [fn(p) for p in all_chg]+[fn(p) for p in all_jn])
        print(f"  {label:24s} | AUC vs TrueNeg={auc_tn:.4f} | AUC vs JitterNeg={auc_jn:.4f}")


@torch.inference_mode()
def check_block23_anisotropy() -> None:
    """Verify whether Block 22 -> Block 23 cosine cliff is anisotropic mean-shift vs real signal collapse."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_dir = str(env_config.MODELS_DIR / "Qwen3-VL-2B-Instruct")
    processor = AutoProcessor.from_pretrained(model_dir)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    ).eval()
    visual = model.model.visual
    device = next(visual.parameters()).device

    s0 = [env_config.VDIFF_DIR / "data" / "train-00000-of-00009.parquet"]
    items = list(dataset_io.iter_vdiff_shards(s0, decode_images=False))
    sem_items = [it for it in items if it.group == "semantic"][:10]
    low_items = [it for it in items if it.group == "low_level"][:10]
    jn_items = [dataset_io.make_jitter_negative(it) for it in sem_items[:10]]

    print("\n=== 6. BLOCK-23 ANISOTROPY & RELATIVE-L2 VERIFICATION (10 pairs/group) ===")
    for gname, glist in [("semantic", sem_items), ("low_level", low_items), ("jitter_neg", jn_items)]:
        raw_cos, cen_cos, rel_l2, mean_norm_ratio = [], [], [], []
        for it in glist:
            im_a, im_b = it.ensure_decoded()
            if im_b.size != im_a.size:
                im_b = im_b.resize(im_a.size)
            proc = processor.image_processor(
                images=[im_a, im_b],
                return_tensors="pt",
                size={"shortest_edge": 128 * 32 * 32, "longest_edge": 512 * 32 * 32},
            )
            pv = proc["pixel_values"].to(device)
            gthw = proc["image_grid_thw"].to(device)
            n = int(gthw[0].prod().item())
            it.release_images()

            r_c, c_c, l2_c, mn_c = [], [], [], []

            def _record(ha: torch.Tensor, hb: torch.Tensor) -> None:
                ha_f, hb_f = ha.float(), hb.float()
                # Raw cosine distance
                r_c.append(float((1.0 - (F.normalize(ha_f, dim=-1) * F.normalize(hb_f, dim=-1)).sum(-1)).mean().item()))
                # Token-centered cosine distance (removes shared global sink/mean vector!)
                mu = 0.5 * (ha_f.mean(0, keepdim=True) + hb_f.mean(0, keepdim=True))
                ha_c, hb_c = ha_f - mu, hb_f - mu
                c_c.append(float((1.0 - (F.normalize(ha_c, dim=-1) * F.normalize(hb_c, dim=-1)).sum(-1)).mean().item()))
                # Scale-invariant relative L2: ||ha - hb|| / (||ha - mu|| + ||hb - mu||)/2
                denom = 0.5 * (ha_c.norm(dim=-1) + hb_c.norm(dim=-1)).clamp(min=1e-6)
                l2_c.append(float(((ha_f - hb_f).norm(dim=-1) / denom).mean().item()))
                # Anisotropy metric: ||mean_token|| / mean(||token||)
                mn_c.append(float((mu.norm() / ha_f.norm(dim=-1).mean().clamp(min=1e-6)).item()))

            def mk_hook():
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    _record(h[:n], h[n : 2 * n])
                return _h

            hdls = [blk.register_forward_hook(mk_hook()) for blk in visual.blocks]
            try:
                vis_out = visual(pv, grid_thw=gthw)
            finally:
                for hd in hdls:
                    hd.remove()
            merged = vis_out.pooler_output
            nm = merged.shape[0] // 2
            _record(merged[:nm], merged[nm : 2 * nm])

            raw_cos.append(r_c)
            cen_cos.append(c_c)
            rel_l2.append(l2_c)
            mean_norm_ratio.append(mn_c)

        rc = np.mean(raw_cos, axis=0)
        cc = np.mean(cen_cos, axis=0)
        rl = np.mean(rel_l2, axis=0)
        mn = np.mean(mean_norm_ratio, axis=0)
        print(f"  GROUP={gname:10s}:")
        for st in (2, 5, 11, 17, 21, 22, 23, 24):
            sname = f"B{st:02d}" if st < 24 else "Mrg"
            print(f"    {sname}: raw_cos={rc[st]:.4f} | centered_cos={cc[st]:.4f} | rel_L2={rl[st]:.4f} | anisotropy(||mu||/||h||)={mn[st]:.4f}")


if __name__ == "__main__":
    audit_saved_runs()
    check_block23_anisotropy()
