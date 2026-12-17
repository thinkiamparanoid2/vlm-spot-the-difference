"""Exact paired McNemar significance tests & conditional lift tables across finished JSONL runs.

CPU-only analysis script (zero GPU usage).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402


def mcnemar_pair(recs_a: dict[str, dict], recs_b: dict[str, dict]) -> dict:
    common = sorted(set(recs_a.keys()) & set(recs_b.keys()))
    n = len(common)
    acc_a = 100.0 * sum(recs_a[k]["correct"] for k in common) / n
    acc_b = 100.0 * sum(recs_b[k]["correct"] for k in common) / n
    # b01: A wrong, B right (B wins); b10: A right, B wrong (A wins)
    b01 = sum(1 for k in common if recs_a[k]["correct"] == 0 and recs_b[k]["correct"] == 1)
    b10 = sum(1 for k in common if recs_a[k]["correct"] == 1 and recs_b[k]["correct"] == 0)
    disc = b01 + b10
    p_val = float(binomtest(b01, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "n": n,
        "acc_a": round(acc_a, 2),
        "acc_b": round(acc_b, 2),
        "delta": round(acc_b - acc_a, 2),
        "b_wins": b01,
        "a_wins": b10,
        "p_mcnemar": p_val,
    }


def load_by_suite_method(path: Path) -> dict[tuple[str, str], dict[str, dict]]:
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        suite = r.get("suite", "all")
        out.setdefault((suite, r["method"]), {})[r["id"]] = r
    return out


def fmt_p(p: float) -> str:
    if p < 1e-6:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.5f}"
    return f"{p:.4f}"


def main() -> None:
    report: dict = {}

    # 1. Full 1,756 VDiff-Bench (V1 + V2 merged = all 12 arms on exact same 2,536 pairs!)
    p_full = env_config.RUNS_DIR / "full_vdiff_qwen3vl_2b.jsonl"
    p_full_v2 = env_config.RUNS_DIR / "full_vdiff_v2_qwen3vl_2b.jsonl"
    if p_full.exists():
        d = load_by_suite_method(p_full)
        if p_full_v2.exists():
            d2 = load_by_suite_method(p_full_v2)
            d.update(d2)
        print("=== FULL VDIFF-BENCH ALL 12 ARMS (Qwen3-VL-2B, N=1,756 + 780 controls) ===")
        full_tests = {}
        pairs = [
            ("vdiff_official", "B0", "B1_pixel_roi"),
            ("vdiff_official", "B0", "B1_pixel_roi_gated"),
            ("vdiff_official", "B0", "B2_vit_roi"),
            ("vdiff_official", "B0", "B2_early_vit_roi"),
            ("vdiff_official", "B1_pixel_roi_gated", "B2_early_vit_roi"),
            ("vdiff_official", "B2_vit_roi", "B2_early_vit_roi"),
            ("vdiff_official", "B0", "B3a_patch1to1_only"),
            ("vdiff_official", "B0", "B3b_visual_diff_card"),
            ("vdiff_official", "B0", "B3_lowlevel"),
            ("vdiff_official", "B0", "DeltaGate"),
            ("vdiff_official", "B0", "DeltaGate_v2"),
            ("vdiff_official", "B0", "DeltaGate_v2_SymGate"),
            ("vdiff_official", "B0", "DeltaGate_v3_Joint"),
            ("vdiff_official", "DeltaGate", "DeltaGate_v2_SymGate"),
            ("vdiff_official", "DeltaGate", "DeltaGate_v3_Joint"),
            ("vdiff_official", "DeltaGate_v2_SymGate", "DeltaGate_v3_Joint"),
            ("vdiff_official", "B1_pixel_roi", "DeltaGate_v3_Joint"),
            ("true_negative", "B0", "B1_pixel_roi"),
            ("true_negative", "B0", "DeltaGate_v2_SymGate"),
            ("true_negative", "B0", "DeltaGate_v3_Joint"),
            ("jitter_negative", "B0", "B1_pixel_roi"),
            ("jitter_negative", "B0", "DeltaGate_v2_SymGate"),
            ("jitter_negative", "B0", "DeltaGate_v3_Joint"),
            ("jitter_changed", "B0", "DeltaGate_v3_Joint"),
        ]
        for suite, ma, mb in pairs:
            if (suite, ma) in d and (suite, mb) in d:
                res = mcnemar_pair(d[(suite, ma)], d[(suite, mb)])
                full_tests[f"{suite}::{ma}_vs_{mb}"] = res
                print(
                    f"  {suite:15s} | {ma:20s} -> {mb:20s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                    f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
                )
        if ("vdiff_official", "B2_early_vit_roi") in d:
            sem_b0 = {k: v for k, v in d[("vdiff_official", "B0")].items() if v["group"] == "semantic"}
            sem_b1g = {k: v for k, v in d[("vdiff_official", "B1_pixel_roi_gated")].items() if v["group"] == "semantic"}
            sem_b2m = {k: v for k, v in d[("vdiff_official", "B2_vit_roi")].items() if v["group"] == "semantic"}
            sem_b2e = {k: v for k, v in d[("vdiff_official", "B2_early_vit_roi")].items() if v["group"] == "semantic"}
            for lbl, ra, rb in [
                ("B0_vs_B2_early_sem1087", sem_b0, sem_b2e),
                ("B1gated_vs_B2_early_sem1087", sem_b1g, sem_b2e),
                ("B2mid_vs_B2_early_sem1087", sem_b2m, sem_b2e),
            ]:
                res = mcnemar_pair(ra, rb)
                full_tests[lbl] = res
                print(
                    f"  {'vdiff_sem1087':15s} | {lbl:44s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                    f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
                )
        report["full_vdiff_12arm"] = full_tests

    # 2. V2 Ablation (N=500 + 390 controls)
    p_v2 = env_config.RUNS_DIR / "v2_ablation_qwen3vl_2b.jsonl"
    if p_v2.exists():
        d = load_by_suite_method(p_v2)
        print("\n=== V2 6-ARM ABLATION (Qwen3-VL-2B, N=500 + 390 controls) ===")
        v2_tests = {}
        pairs = [
            ("vdiff_official", "B0", "B1_pixel_roi_gated"),
            ("vdiff_official", "B0", "B2_early_vit_roi"),
            ("vdiff_official", "B1_pixel_roi_gated", "B2_early_vit_roi"),
            ("vdiff_official", "B0", "B3b_visual_diff_card"),
            ("vdiff_official", "B0", "DeltaGate_v2"),
            ("vdiff_official", "B0", "DeltaGate_v2_SymGate"),
            ("true_negative", "B0", "DeltaGate_v2_SymGate"),
            ("jitter_negative", "B0", "DeltaGate_v2_SymGate"),
        ]
        for suite, ma, mb in pairs:
            res = mcnemar_pair(d[(suite, ma)], d[(suite, mb)])
            v2_tests[f"{suite}::{ma}_vs_{mb}"] = res
            print(
                f"  {suite:15s} | {ma:20s} -> {mb:20s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
            )
        # Semantic subset (N=300) for B0 vs B2_early_vit_roi and B1_pixel_roi_gated vs B2_early_vit_roi
        sem_b0 = {k: v for k, v in d[("vdiff_official", "B0")].items() if v["group"] == "semantic"}
        sem_b1g = {k: v for k, v in d[("vdiff_official", "B1_pixel_roi_gated")].items() if v["group"] == "semantic"}
        sem_b2e = {k: v for k, v in d[("vdiff_official", "B2_early_vit_roi")].items() if v["group"] == "semantic"}
        for lbl, ra, rb in [("B0_vs_B2_early_sem", sem_b0, sem_b2e), ("B1gated_vs_B2_early_sem", sem_b1g, sem_b2e)]:
            res = mcnemar_pair(ra, rb)
            v2_tests[lbl] = res
            print(
                f"  {'vdiff_sem300':15s} | {lbl:44s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
            )
        report["v2_ablation"] = v2_tests

    # 3. VLM-SubtleBench (N=400 + localized N=255 excluding quantity)
    p_sb = env_config.RUNS_DIR / "subtlebench_400_qwen3vl_2b.jsonl"
    if p_sb.exists():
        d = load_by_suite_method(p_sb)
        print("\n=== VLM-SUBTLEBENCH (Qwen3-VL-2B, N=400 + Localized N=255) ===")
        sb_tests = {}
        for ma, mb in [
            ("B0", "B1_pixel_roi_gated"),
            ("B0", "B1_pixel_roi"),
            ("B0", "B2_early_vit_roi"),
            ("B1_pixel_roi_gated", "B2_early_vit_roi"),
            ("B0", "DeltaGate_v2"),
        ]:
            res = mcnemar_pair(d[("all", ma)], d[("all", mb)])
            sb_tests[f"all400::{ma}_vs_{mb}"] = res
            print(
                f"  {'subtle_400':15s} | {ma:20s} -> {mb:20s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
            )
        # Localized subset (excluding global multi-object quantity counting)
        loc_b0 = {k: v for k, v in d[("all", "B0")].items() if v["category"] != "quantity"}
        loc_b1g = {k: v for k, v in d[("all", "B1_pixel_roi_gated")].items() if v["category"] != "quantity"}
        loc_b1 = {k: v for k, v in d[("all", "B1_pixel_roi")].items() if v["category"] != "quantity"}
        loc_b2e = {k: v for k, v in d[("all", "B2_early_vit_roi")].items() if v["category"] != "quantity"}
        for lbl, ra, rb in [
            ("B0_vs_B1gated_loc255", loc_b0, loc_b1g),
            ("B0_vs_B1uncap_loc255", loc_b0, loc_b1),
            ("B0_vs_B2early_loc255", loc_b0, loc_b2e),
            ("B1gated_vs_B2early_loc255", loc_b1g, loc_b2e),
            ("B1uncap_vs_B2early_loc255", loc_b1, loc_b2e),
        ]:
            res = mcnemar_pair(ra, rb)
            sb_tests[lbl] = res
            print(
                f"  {'subtle_loc255':15s} | {lbl:44s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
            )
        report["subtlebench_400"] = sb_tests

    # 4. InternVL3.5-2B (if finished)
    p_ivl = env_config.RUNS_DIR / "vdiff_internvl35_2b.jsonl"
    if p_ivl.exists() and len(p_ivl.read_text(encoding="utf-8").splitlines()) >= 6000:
        d = load_by_suite_method(p_ivl)
        print("\n=== INTERNVL3.5-2B CROSS-ARCH (N=500 + 390 controls) ===")
        ivl_tests = {}
        for suite, ma, mb in [
            ("vdiff_official", "B0", "B1_pixel_roi"),
            ("vdiff_official", "B0", "B1_pixel_roi_gated"),
            ("vdiff_official", "B0", "B2_early_vit_roi"),
            ("vdiff_official", "B0", "B3a_patch1to1_only"),
            ("vdiff_official", "B0", "B3b_visual_diff_card"),
            ("vdiff_official", "B0", "DeltaGate_v2"),
            ("vdiff_official", "B0", "DeltaGate_v2_SymGate"),
            ("vdiff_official", "B0", "DeltaGate_v3_Joint"),
            ("vdiff_official", "DeltaGate_v2_SymGate", "DeltaGate_v3_Joint"),
            ("true_negative", "B0", "B1_pixel_roi"),
            ("true_negative", "B0", "DeltaGate_v2_SymGate"),
            ("true_negative", "B0", "DeltaGate_v3_Joint"),
            ("jitter_negative", "B0", "B1_pixel_roi"),
            ("jitter_negative", "B0", "DeltaGate_v2_SymGate"),
            ("jitter_negative", "B0", "DeltaGate_v3_Joint"),
        ]:
            if (suite, ma) in d and (suite, mb) in d:
                res = mcnemar_pair(d[(suite, ma)], d[(suite, mb)])
                ivl_tests[f"{suite}::{ma}_vs_{mb}"] = res
                print(
                    f"  {suite:15s} | {ma:20s} -> {mb:20s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                    f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
                )
        report["internvl35_2b"] = ivl_tests

    # 5. Qwen3-VL-8B Scale Validation (N=300 + 260 controls)
    p_q8 = env_config.RUNS_DIR / "vdiff_qwen3vl_8b.jsonl"
    if p_q8.exists() and len(p_q8.read_text(encoding="utf-8").splitlines()) >= 3000:
        d = load_by_suite_method(p_q8)
        print("\n=== QWEN3-VL-8B SCALE VALIDATION (N=300 + 260 controls) ===")
        q8_tests = {}
        for suite, ma, mb in [
            ("vdiff_official", "B0", "B1_pixel_roi"),
            ("vdiff_official", "B0", "B1_pixel_roi_gated"),
            ("vdiff_official", "B0", "B2_early_vit_roi"),
            ("vdiff_official", "B1_pixel_roi_gated", "B2_early_vit_roi"),
            ("vdiff_official", "B1_pixel_roi", "B2_early_vit_roi"),
            ("vdiff_official", "B0", "B3b_visual_diff_card"),
            ("vdiff_official", "B0", "DeltaGate_v3_Joint"),
            ("vdiff_official", "B1_pixel_roi", "DeltaGate_v3_Joint"),
            ("true_negative", "B0", "B1_pixel_roi"),
            ("true_negative", "B0", "DeltaGate_v3_Joint"),
            ("jitter_negative", "B0", "B1_pixel_roi"),
            ("jitter_negative", "B0", "DeltaGate_v3_Joint"),
        ]:
            if (suite, ma) in d and (suite, mb) in d:
                res = mcnemar_pair(d[(suite, ma)], d[(suite, mb)])
                q8_tests[f"{suite}::{ma}_vs_{mb}"] = res
                print(
                    f"  {suite:15s} | {ma:20s} -> {mb:20s} | {res['acc_a']:5.2f}% -> {res['acc_b']:5.2f}% "
                    f"({res['delta']:+6.2f}) | +{res['b_wins']}/-{res['a_wins']} | p={fmt_p(res['p_mcnemar'])}"
                )
        report["qwen3vl_8b"] = q8_tests

    out_path = env_config.AUDITS_DIR / "mcnemar_significance_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved significance audit -> {out_path}")


if __name__ == "__main__":
    main()
