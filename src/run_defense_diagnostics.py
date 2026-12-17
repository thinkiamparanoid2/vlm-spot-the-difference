"""Comprehensive Defense Red-Team Diagnostic Suite on the Perceptual Scene-Disjoint Split (v2).

All sampling across timing (100 pairs), linear decodability probes, and OOD control suites uses
stratified sampling across all 10 categories (zero unshuffled head-slicing).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

import dataset_io  # noqa: E402
import diff_signals  # noqa: E402
import run_benchmark  # noqa: E402
import splits_and_ood  # noqa: E402
import vit_probing  # noqa: E402


def build_sensor_text_only_messages(
    item: dataset_io.DiffItem,
    ll_sig: diff_signals.LowLevelSignals,
    ll_tau: diff_signals.NullThresholds,
) -> tuple[list[dict], dict]:
    """Zero-image baseline: pass ONLY the classical low-level sensor note (if triggered) + MCQ options."""
    opts = run_benchmark.format_options_block(item.choices)
    ll_note = diff_signals.format_low_level_diagnostic(ll_sig, ll_tau)
    extra = f"\n{ll_note}\n" if ll_note is not None else "\n"
    prompt = (
        "You are given image A and image B."
        + extra
        + "Choose the option that correctly describes a real difference between image A and image B.\n"
        + opts
    )
    return [{"role": "user", "content": [{"type": "text", "text": prompt}]}], {
        "intervened_roi": False,
        "intervened_lowlevel": ll_note is not None,
    }


@torch.inference_mode()
def extract_multistage_probe_vectors(
    model,
    processor,
    img_a,
    img_b,
    probe_max_pixels: int = 512 * 32 * 32,
) -> dict[str, np.ndarray]:
    visual = model.model.visual
    device = next(visual.parameters()).device
    if img_b.size != img_a.size:
        img_b = img_b.resize(img_a.size)

    proc = processor.image_processor(
        images=[img_a, img_b],
        return_tensors="pt",
        size={"shortest_edge": 128 * 32 * 32, "longest_edge": probe_max_pixels},
    )
    pixel_values = proc["pixel_values"].to(device)
    grid_thw = proc["image_grid_thw"].to(device)
    n_patches = int(grid_thw[0].prod().item())
    n_blocks = len(visual.blocks)

    captured: dict[str, torch.Tensor] = {}

    def summarize_pair(ha: torch.Tensor, hb: torch.Tensor) -> np.ndarray:
        ha_f = ha.float()
        hb_f = hb.float()
        d_mean = hb_f.mean(dim=0) - ha_f.mean(dim=0)
        d_std = hb_f.std(dim=0) - ha_f.std(dim=0)
        tok_l2 = (hb_f - ha_f).norm(dim=-1)
        k = max(1, int(round(0.10 * tok_l2.numel())))
        top10 = torch.topk(tok_l2, k).values.mean().unsqueeze(0)
        mean_l2 = tok_l2.mean().unsqueeze(0)
        return torch.cat([d_mean, d_std, top10, mean_l2], dim=0).cpu().numpy().astype(np.float32)

    h_pe = visual.patch_embed.register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("pe", out.detach())
    )
    h_b3 = visual.blocks[min(3, n_blocks - 1)].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__(
            "b3", (out[0] if isinstance(out, tuple) else out).detach()
        )
    )
    h_last = visual.blocks[n_blocks - 1].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__(
            "last", (out[0] if isinstance(out, tuple) else out).detach()
        )
    )
    try:
        vis_out = visual(pixel_values, grid_thw=grid_thw)
    finally:
        h_pe.remove()
        h_b3.remove()
        h_last.remove()

    merged = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out[1]
    n_merged = merged.shape[0] // 2
    pe = captured["pe"].reshape(2 * n_patches, -1)
    b3 = captured["b3"]
    last = captured["last"]

    return {
        "stage0_patchembed": summarize_pair(pe[:n_patches], pe[n_patches:]),
        "stage1_early_b3": summarize_pair(b3[:n_patches], b3[n_patches:]),
        "stage2_late_premerger": summarize_pair(last[:n_patches], last[n_patches:]),
        "stage3_postmerger": summarize_pair(merged[:n_merged], merged[n_merged:]),
    }


def run_linear_probe_experiment(
    model,
    processor,
    train_items: list[dataset_io.DiffItem],
    val_items: list[dataset_io.DiffItem],
    test_items: list[dataset_io.DiffItem],
    seed: int = 42,
) -> dict:
    """Fit L2-regularized linear probes on stratified scene-disjoint train, tune C on val, evaluate once on test."""
    print("\n[Probe] Extracting multi-stage ViT delta features on STRATIFIED scene-disjoint train/val/test...", flush=True)
    stages = ["stage0_patchembed", "stage1_early_b3", "stage2_late_premerger", "stage3_postmerger"]
    ll_cats = sorted(dataset_io.LOW_LEVEL_CATEGORIES)
    cat_to_idx = {c: i for i, c in enumerate(ll_cats)}

    def collect_features(split_list: list[dataset_io.DiffItem], per_cat_chg: int, per_cat_neg: int, use_ood_neg: bool, s_off: int):
        X_ll = {s: [] for s in stages}
        y_ll = []
        X_bin = {s: [] for s in stages}
        y_bin = []

        ll_sub = [it for it in split_list if it.group == "low_level"]
        chg_sub = run_benchmark.select_stratified_items(split_list, per_cat=per_cat_chg, seed=seed + s_off)
        neg_src = run_benchmark.select_stratified_items(split_list, per_cat=per_cat_neg, seed=seed + s_off + 300)

        extracted_cache: dict[str, dict[str, np.ndarray]] = {}
        union_items = {it.id: it for it in (ll_sub + chg_sub)}
        for it in union_items.values():
            im1, im2 = it.ensure_decoded()
            extracted_cache[it.id] = extract_multistage_probe_vectors(model, processor, im1, im2)
            it.release_images()

        for it in ll_sub:
            for s in stages:
                X_ll[s].append(extracted_cache[it.id][s])
            y_ll.append(cat_to_idx[it.category])

        for it in chg_sub:
            for s in stages:
                X_bin[s].append(extracted_cache[it.id][s])
            y_bin.append(1)

        for idx, it in enumerate(neg_src):
            if use_ood_neg:
                neg_it = (
                    splits_and_ood.make_ood_geom_negative(it)
                    if idx % 2 == 0
                    else splits_and_ood.make_ood_sensor_negative(it)
                )
            else:
                neg_it = (
                    dataset_io.make_true_negative(it)
                    if idx % 2 == 0
                    else dataset_io.make_jitter_negative(it, dx=2, dy=1, jpeg_quality=88)
                )
            im1, im2 = neg_it.ensure_decoded()
            vecs = extract_multistage_probe_vectors(model, processor, im1, im2)
            for s in stages:
                X_bin[s].append(vecs[s])
            y_bin.append(0)

        return (
            {s: np.stack(X_ll[s], axis=0) for s in stages},
            np.asarray(y_ll, dtype=np.int64),
            {s: np.stack(X_bin[s], axis=0) for s in stages},
            np.asarray(y_bin, dtype=np.int64),
        )

    Xll_tr, yll_tr, Xb_tr, yb_tr = collect_features(train_items, per_cat_chg=35, per_cat_neg=25, use_ood_neg=False, s_off=1)
    Xll_va, yll_va, Xb_va, yb_va = collect_features(val_items, per_cat_chg=15, per_cat_neg=11, use_ood_neg=False, s_off=2)
    Xll_te, yll_te, Xb_te, yb_te = collect_features(test_items, per_cat_chg=35, per_cat_neg=25, use_ood_neg=True, s_off=3)

    results: dict = {
        "n_lowlevel_train_val_test": [int(len(yll_tr)), int(len(yll_va)), int(len(yll_te))],
        "n_binary_train_val_test": [int(len(yb_tr)), int(len(yb_va)), int(len(yb_te))],
        "all_10_categories_stratified": True,
        "stages": {},
    }

    for s in stages:
        scaler_ll = StandardScaler().fit(Xll_tr[s])
        tr_ll, va_ll, te_ll = scaler_ll.transform(Xll_tr[s]), scaler_ll.transform(Xll_va[s]), scaler_ll.transform(Xll_te[s])
        best_c_ll, best_va_ll = 0.1, -1.0
        for c in (0.001, 0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=1000).fit(tr_ll, yll_tr)
            acc_va = float(accuracy_score(yll_va, clf.predict(va_ll)))
            if acc_va > best_va_ll:
                best_va_ll, best_c_ll = acc_va, c
        clf_ll = LogisticRegression(C=best_c_ll, max_iter=1000).fit(tr_ll, yll_tr)
        acc_te_ll = round(100.0 * float(accuracy_score(yll_te, clf_ll.predict(te_ll))), 2)

        scaler_b = StandardScaler().fit(Xb_tr[s])
        tr_b, va_b, te_b = scaler_b.transform(Xb_tr[s]), scaler_b.transform(Xb_va[s]), scaler_b.transform(Xb_te[s])
        best_c_b, best_va_b = 0.1, -1.0
        for c in (0.001, 0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=1000).fit(tr_b, yb_tr)
            auc_va = float(roc_auc_score(yb_va, clf.predict_proba(va_b)[:, 1]))
            if auc_va > best_va_b:
                best_va_b, best_c_b = auc_va, c
        clf_b = LogisticRegression(C=best_c_b, max_iter=1000).fit(tr_b, yb_tr)
        probs_te = clf_b.predict_proba(te_b)[:, 1]
        auc_te_b = round(float(roc_auc_score(yb_te, probs_te)), 4)
        acc_te_b = round(100.0 * float(accuracy_score(yb_te, clf_b.predict(te_b))), 2)

        results["stages"][s] = {
            "dim": int(Xll_tr[s].shape[1]),
            "lowlevel_4way_test_acc_pct": acc_te_ll,
            "lowlevel_best_C": best_c_ll,
            "changed_vs_ood_neg_test_auc": auc_te_b,
            "changed_vs_ood_neg_test_acc_pct": acc_te_b,
            "binary_best_C": best_c_b,
        }
        print(
            f"  [LinearProbe {s:22s}] 4-way LowLevel Test Acc={acc_te_ll:5.2f}% | Changed-vs-OOD AUC={auc_te_b:.4f} (Acc={acc_te_b:5.2f}%)",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=str(env_config.MODELS_DIR / "Qwen3-VL-2B-Instruct"))
    ap.add_argument("--run-name", type=str, default="defense_diag_v2_qwen3vl_2b")
    ap.add_argument("--native-max-pixels", type=int, default=1600 * 32 * 32)
    ap.add_argument("--ood-per-cat", type=int, default=12, help="12 per cat x 10 cats = 120 stratified OOD negatives")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env_config.set_seed(args.seed)
    split_manifest = splits_and_ood.load_locked_split()
    assert split_manifest.get("version") == "v2_perceptual_scene_disjoint"
    id_to_split = split_manifest["id_to_split"]

    all_items = list(dataset_io.iter_vdiff_shards(decode_images=False))
    train_items = [it for it in all_items if id_to_split[it.id] == "train"]
    val_items = [it for it in all_items if id_to_split[it.id] == "val"]
    test_items = [it for it in all_items if id_to_split[it.id] == "test"]
    print(
        f"[Split v2 Perceptual] train={len(train_items)}, val={len(val_items)}, held-out test={len(test_items)} "
        f"(min cross-split 16x16 MAE={split_manifest['min_cross_split_16x16_mae']})",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    ).eval()
    choice_token_ids = {
        k: processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in ("A", "B", "C", "D")
    }
    prober = vit_probing.Qwen3VLViTProber(model, processor)

    calib_sub = run_benchmark.select_stratified_items(train_items, per_cat=8, seed=args.seed + 77)
    calib_imgs = [it.ensure_decoded()[0] for it in calib_sub]
    ll_tau = diff_signals.calibrate_null_thresholds(calib_imgs)
    vit_tau = vit_probing.calibrate_vit_null_thresholds(prober, calib_imgs[:40])
    for it in calib_sub:
        it.release_images()
    del calib_imgs
    print(f"[Train-Only Calib] ll_tau={ll_tau}\n[Train-Only Calib] vit_tau={vit_tau}", flush=True)

    # 1. Stratified CUDA-Synchronized Wall-Clock Latency Audit (10 warmup + 100 stratified test pairs: 10 per category!)
    print("\n[1/4] Running stratified CUDA-synchronized stage latency audit (10 per category = 100 test pairs)...", flush=True)
    warmup_sub = run_benchmark.select_stratified_items(test_items, per_cat=1, seed=args.seed + 11)
    timed_sub = run_benchmark.select_stratified_items(test_items, per_cat=10, seed=args.seed + 22)
    timing_pool = warmup_sub + timed_sub

    lat_sig, lat_probe = [], []
    lat_vlm = defaultdict(list)
    lat_total = defaultdict(list)
    timed_methods = ["B0", "B2_early_vit_roi", "DeltaGate_v3_Joint", "B0_native_1600", "B2_early_vit_roi_native_1600"]

    for idx, it in enumerate(timing_pool):
        im1, im2 = it.ensure_decoded()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ll_sig = diff_signals.extract_low_level_signals(im1, im2)
        t1 = time.perf_counter()
        vit_res = prober.probe_pair(im1, im2)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        sig_ms = (t1 - t0) * 1000.0
        prb_ms = (t2 - t1) * 1000.0

        for m in timed_methods:
            torch.cuda.synchronize()
            tm0 = time.perf_counter()
            if m == "B0_native_1600":
                msgs, _ = run_benchmark.build_messages_for_method(
                    "B0", it, ll_sig, ll_tau, vit_res, vit_tau, full_max_pixels=args.native_max_pixels
                )
            elif m == "B2_early_vit_roi_native_1600":
                msgs, _ = run_benchmark.build_messages_for_method(
                    "B2_early_vit_roi",
                    it,
                    ll_sig,
                    ll_tau,
                    vit_res,
                    vit_tau,
                    full_max_pixels=args.native_max_pixels,
                    crop_max_pixels=384 * 32 * 32,
                )
            else:
                msgs, _ = run_benchmark.build_messages_for_method(m, it, ll_sig, ll_tau, vit_res, vit_tau)
            run_benchmark.run_single_vlm_choice(model, processor, msgs, choice_token_ids)
            torch.cuda.synchronize()
            vlm_ms = (time.perf_counter() - tm0) * 1000.0

            if idx >= len(warmup_sub):
                lat_vlm[m].append(vlm_ms)
                if m in ("B0", "B0_native_1600"):
                    lat_total[m].append(vlm_ms)
                elif "B2_early_vit_roi" in m:
                    lat_total[m].append(prb_ms + vlm_ms)
                else:
                    lat_total[m].append(sig_ms + prb_ms + vlm_ms)

        if idx >= len(warmup_sub):
            lat_sig.append(sig_ms)
            lat_probe.append(prb_ms)
        it.release_images()

    def stat_ms(arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean_ms": round(float(a.mean()), 1),
            "median_ms": round(float(np.median(a)), 1),
            "p90_ms": round(float(np.percentile(a, 90)), 1),
        }

    timing_summary = {
        "stratified_10_per_category": True,
        "lowlevel_signal_extract": stat_ms(lat_sig),
        "early_vit_probe_pair": stat_ms(lat_probe),
        "methods_vlm_only": {m: stat_ms(v) for m, v in lat_vlm.items()},
        "methods_end_to_end_total": {m: stat_ms(v) for m, v in lat_total.items()},
        "end_to_end_ratio_vs_B0": {
            m: round(float(np.mean(lat_total[m]) / np.mean(lat_total["B0"])), 3) for m in timed_methods
        },
    }
    print("[Timing Summary]", json.dumps(timing_summary, indent=2), flush=True)

    # 2. Stratified Linear Decodability Probe
    probe_summary = run_linear_probe_experiment(model, processor, train_items, val_items, test_items, seed=args.seed)

    # 3 & 4. Held-Out Test Evaluation: B_sensor_text_only + Native-1600px + Stratified Symmetric Unseen OOD Controls
    print("\n[3/4] Evaluating B_sensor_text_only, Native-1600px, and Symmetric OOD Controls on Held-Out Test...", flush=True)
    ood_base = run_benchmark.select_stratified_items(test_items, per_cat=args.ood_per_cat, seed=args.seed + 88)
    ood_geom_neg = [splits_and_ood.make_ood_geom_negative(it) for it in ood_base]
    ood_iso_neg = [splits_and_ood.make_ood_sensor_negative(it) for it in ood_base]
    ood_sem_base = [
        it for it in run_benchmark.select_stratified_items(test_items, per_cat=14, seed=args.seed + 99) if it.group == "semantic"
    ]
    ood_geom_chg = [splits_and_ood.make_ood_geom_changed(it) for it in ood_sem_base]

    eval_suites = test_items + ood_geom_neg + ood_iso_neg + ood_geom_chg
    diag_methods = [
        "B_sensor_text_only",
        "B0",
        "B1_pixel_roi",
        "B2_early_vit_roi",
        "B3b_visual_diff_card",
        "DeltaGate",
        "DeltaGate_v3_Joint",
        "B0_native_1600",
        "B2_early_vit_roi_native_1600",
    ]

    run_jsonl = env_config.RUNS_DIR / f"{args.run_name}.jsonl"
    done_keys: set[str] = set()

    prev_full = env_config.RUNS_DIR / "full_vdiff_qwen3vl_2b.jsonl"
    test_id_set = {it.id for it in test_items}
    if not run_jsonl.exists() and prev_full.exists():
        seeded = 0
        with run_jsonl.open("w", encoding="utf-8") as fseed:
            for line in prev_full.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["suite"] == "vdiff_official" and r["id"] in test_id_set and r["method"] in ("B0", "B1_pixel_roi"):
                    fseed.write(json.dumps(r) + "\n")
                    seeded += 1
        print(f"[Pre-seed] Reused {seeded} deterministic threshold-free B0/B1 test records.", flush=True)

    if run_jsonl.exists():
        for line in run_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add(f"{r['suite']}::{r['method']}::{r['id']}")

    t0 = time.time()
    with run_jsonl.open("a", encoding="utf-8") as fout:
        for idx, item in enumerate(eval_suites, start=1):
            pending = [m for m in diag_methods if f"{item.suite}::{m}::{item.id}" not in done_keys]
            if not pending:
                continue
            im1, im2 = item.ensure_decoded()
            ll_sig = diff_signals.extract_low_level_signals(im1, im2)
            vit_res = prober.probe_pair(im1, im2)

            for m in pending:
                tm = time.perf_counter()
                if m == "B_sensor_text_only":
                    msgs, meta = build_sensor_text_only_messages(item, ll_sig, ll_tau)
                elif m == "B0_native_1600":
                    msgs, meta = run_benchmark.build_messages_for_method(
                        "B0", item, ll_sig, ll_tau, vit_res, vit_tau, full_max_pixels=args.native_max_pixels
                    )
                elif m == "B2_early_vit_roi_native_1600":
                    msgs, meta = run_benchmark.build_messages_for_method(
                        "B2_early_vit_roi",
                        item,
                        ll_sig,
                        ll_tau,
                        vit_res,
                        vit_tau,
                        full_max_pixels=args.native_max_pixels,
                        crop_max_pixels=384 * 32 * 32,
                    )
                else:
                    msgs, meta = run_benchmark.build_messages_for_method(
                        m, item, ll_sig, ll_tau, vit_res, vit_tau
                    )
                pred, _, _ = run_benchmark.run_single_vlm_choice(model, processor, msgs, choice_token_ids)
                rec = {
                    "id": item.id,
                    "suite": item.suite,
                    "category": item.category,
                    "group": item.group,
                    "method": m,
                    "ground_truth": item.ground_truth,
                    "no_diff_label": item.no_diff_label,
                    "pred": pred,
                    "correct": int(pred == item.ground_truth),
                    "picked_no_diff": int(pred == item.no_diff_label),
                    "latency_sec": round(time.perf_counter() - tm, 4),
                    **meta,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done_keys.add(f"{item.suite}::{m}::{item.id}")

            item.release_images()
            if idx % 50 == 0 or idx == len(eval_suites):
                torch.cuda.empty_cache()
                print(
                    f"[Diag Progress] {idx}/{len(eval_suites)} | elapsed={(time.time()-t0)/60:.1f}m | peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB",
                    flush=True,
                )

    records = [json.loads(l) for l in run_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_sm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        by_sm[(r["suite"], r["method"])].append(r)

    pct = lambda lst: round(100.0 * sum(r["correct"] for r in lst) / len(lst), 2) if lst else None
    eval_table: dict[str, dict] = {}
    for m in diag_methods:
        off = by_sm[("vdiff_official", m)]
        sem = [r for r in off if r["group"] == "semantic"]
        low = [r for r in off if r["group"] == "low_level"]
        og = by_sm[("ood_geom_negative", m)]
        oi = by_sm[("ood_sensor_negative", m)]
        oc = by_sm[("ood_geom_changed", m)]
        eval_table[m] = {
            "heldout_test_all": pct(off),
            "heldout_test_semantic": pct(sem),
            "heldout_test_lowlevel": pct(low),
            "ood_geom_webp_neg_spec": pct(og),
            "ood_sensor_iso_neg_spec": pct(oi),
            "ood_geom_webp_changed_acc": pct(oc),
            "n_test": len(off),
        }
        print(f"  [{m:28s}] {eval_table[m]}", flush=True)

    full_audit = {
        "split_version": split_manifest["version"],
        "split_counts": split_manifest["counts"],
        "min_cross_split_16x16_mae": split_manifest["min_cross_split_16x16_mae"],
        "timing_audit": timing_summary,
        "linear_probe_audit": probe_summary,
        "heldout_test_and_ood_results": eval_table,
    }
    out_path = env_config.AUDITS_DIR / f"{args.run_name}_audit.json"
    out_path.write_text(json.dumps(full_audit, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved complete defense diagnostic audit -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
