"""Exact two-sided paired McNemar binomial tests across all Neural Bypass & Diagnostic evaluations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402
from scipy.stats import binomtest  # noqa: E402


def load_preds(jsonl_path: Path, method_name: str, suite: str, group_filter: str | None = None) -> dict[str, int]:
    out: dict[str, int] = {}
    if not jsonl_path.exists():
        return out
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["method"] == method_name and r["suite"] == suite:
            if group_filter is None or r.get("group") == group_filter:
                out[r["id"]] = int(r["correct"])
    return out


def paired_mcnemar(a: dict[str, int], b: dict[str, int]) -> dict:
    keys = sorted(set(a.keys()) & set(b.keys()))
    if not keys:
        return {"n": 0}
    n = len(keys)
    acc_a = 100.0 * sum(a[k] for k in keys) / n
    acc_b = 100.0 * sum(b[k] for k in keys) / n
    b_only = sum(1 for k in keys if b[k] == 1 and a[k] == 0)
    a_only = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    disc = b_only + a_only
    pval = float(binomtest(b_only, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n": n,
        "acc_ref_pct": round(acc_a, 2),
        "acc_new_pct": round(acc_b, 2),
        "delta_pct": round(acc_b - acc_a, 2),
        "new_wins_b_only": b_only,
        "ref_wins_a_only": a_only,
        "mcnemar_p_two_sided": pval,
    }


def compare_family(prefix: str) -> dict:
    runs = env_config.RUNS_DIR
    f_b0 = runs / f"{prefix}_B0_aligned_eval.jsonl"
    f_t1 = runs / f"{prefix}_T1_LLM_LoRA_r32_eval.jsonl"
    f_t2 = runs / f"{prefix}_T2_LateDelta_LoRA_eval.jsonl"
    f_t3 = runs / f"{prefix}_T3_EarlyBypass_LoRA_eval.jsonl"

    m_b0 = f"{prefix}_B0_aligned"
    m_t1 = f"{prefix}_T1_LLM_LoRA_r32"
    m_t2 = f"{prefix}_T2_LateDelta_LoRA"
    m_t3 = f"{prefix}_T3_EarlyBypass_LoRA"
    m_t4 = f"{prefix}_T3_EarlyBypass_LoRA_Plus_EarlyROI"

    pairs = [
        ("T1_LoRA_vs_B0", (f_b0, m_b0), (f_t1, m_t1)),
        ("T2_LateDelta_vs_T1_LoRA", (f_t1, m_t1), (f_t2, m_t2)),
        ("T3_EarlyBypass_vs_B0", (f_b0, m_b0), (f_t3, m_t3)),
        ("T3_EarlyBypass_vs_T1_LoRA", (f_t1, m_t1), (f_t3, m_t3)),
        ("T3_EarlyBypass_vs_T2_LateDelta", (f_t2, m_t2), (f_t3, m_t3)),
        ("T4_PlusROI_vs_T3_EarlyBypass", (f_t3, m_t3), (f_t3, m_t4)),
        ("T4_PlusROI_vs_T1_LoRA", (f_t1, m_t1), (f_t3, m_t4)),
        ("T4_PlusROI_vs_T2_LateDelta", (f_t2, m_t2), (f_t3, m_t4)),
        ("T4_PlusROI_vs_B0", (f_b0, m_b0), (f_t3, m_t4)),
    ]

    subsets = [
        ("vdiff_test_all", "vdiff_official", None),
        ("vdiff_test_semantic", "vdiff_official", "semantic"),
        ("vdiff_test_lowlevel", "vdiff_official", "low_level"),
        ("true_negative", "true_negative", None),
        ("indist_jitter_negative", "jitter_negative", None),
        ("ood_geom_webp_neg", "ood_geom_negative", None),
        ("ood_sensor_iso_neg", "ood_sensor_negative", None),
        ("ood_geom_webp_changed", "ood_geom_changed", None),
        ("subtlebench_all_400", "subtlebench_400", None),
    ]

    res: dict = {}
    for comp_name, (fa, ma), (fb, mb) in pairs:
        if not fa.exists() or not fb.exists():
            continue
        res[comp_name] = {}
        for sub_label, suite, grp in subsets:
            pa = load_preds(fa, ma, suite, grp)
            pb = load_preds(fb, mb, suite, grp)
            if pa and pb:
                res[comp_name][sub_label] = paired_mcnemar(pa, pb)
    return res


def main() -> None:
    runs = env_config.RUNS_DIR
    f_8b = runs / "qwen8b_B0_aligned_eval.jsonl"
    q8_block: dict = {}
    if f_8b.exists():
        subsets = [
            ("vdiff_test_all", "vdiff_official", None),
            ("vdiff_test_semantic", "vdiff_official", "semantic"),
            ("vdiff_test_lowlevel", "vdiff_official", "low_level"),
            ("true_negative", "true_negative", None),
            ("indist_jitter_negative", "jitter_negative", None),
            ("ood_geom_webp_neg", "ood_geom_negative", None),
            ("ood_sensor_iso_neg", "ood_sensor_negative", None),
            ("ood_geom_webp_changed", "ood_geom_changed", None),
            ("subtlebench_all_400", "subtlebench_400", None),
        ]
        q8_block["B0_Plus_EarlyROI_vs_B0_8B"] = {}
        for sub_label, suite, grp in subsets:
            pa = load_preds(f_8b, "qwen8b_B0_aligned", suite, grp)
            pb = load_preds(f_8b, "qwen8b_B0_aligned_Plus_EarlyROI", suite, grp)
            if pa and pb:
                q8_block["B0_Plus_EarlyROI_vs_B0_8B"][sub_label] = paired_mcnemar(pa, pb)

    report = {
        "qwen3vl_2b": compare_family("qwen2b"),
        "internvl35_2b": compare_family("internvl2b"),
        "qwen3vl_8b": q8_block,
    }
    out_p = env_config.AUDITS_DIR / "neural_bypass_mcnemar_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved McNemar audit -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
