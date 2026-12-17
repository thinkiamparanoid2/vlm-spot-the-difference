"""Cross-architecture VDiff-Bench + True-Negative + 2px-Jitter runner for OpenGVLab/InternVL3_5-2B-HF."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402

import torch  # noqa: E402
from transformers import AutoProcessor, InternVLForConditionalGeneration  # noqa: E402

import dataset_io  # noqa: E402
import diff_signals  # noqa: E402
import internvl_adapter  # noqa: E402
import run_benchmark  # noqa: E402
import vit_probing  # noqa: E402

DEFAULT_METHODS = [
    "B0",
    "B1_pixel_roi_gated",
    "B2_early_vit_roi",
    "B3a_patch1to1_only",
    "B3b_visual_diff_card",
    "DeltaGate_v2",
    "DeltaGate_v2_SymGate",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="vdiff_internvl35_2b")
    ap.add_argument("--model-dir", type=str, default=str(env_config.MODELS_DIR / "InternVL3_5-2B-HF"))
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--max-per-cat", type=int, default=50, help="0 = full 1,756; >0 = stratified per category")
    ap.add_argument("--neg-per-cat", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env_config.set_seed(args.seed)
    t_start = time.time()

    shard_paths = sorted((env_config.VDIFF_DIR / "data").glob("train-*.parquet"))
    all_official = list(dataset_io.iter_vdiff_shards(shard_paths=shard_paths, decode_images=False))
    official_eval = (
        run_benchmark.select_stratified_items(all_official, per_cat=args.max_per_cat, seed=args.seed)
        if args.max_per_cat > 0
        else all_official
    )
    neg_base = run_benchmark.select_stratified_items(all_official, per_cat=args.neg_per_cat, seed=args.seed + 100)
    tn_suite = [dataset_io.make_true_negative(it) for it in neg_base]
    jit_neg_suite = [dataset_io.make_jitter_negative(it) for it in neg_base]
    jit_chg_suite = [dataset_io.make_jitter_changed(it) for it in neg_base if it.group == "semantic"]

    print(
        f"[InternVL3.5] Suites: official={len(official_eval)}, true_neg={len(tn_suite)}, "
        f"jitter_neg={len(jit_neg_suite)}, jitter_changed={len(jit_chg_suite)}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = InternVLForConditionalGeneration.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    ).eval()
    choice_token_ids = {
        k: processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in ("A", "B", "C", "D")
    }
    print(
        f"[InternVL3.5] Loaded on {model.device} (allocated VRAM: {torch.cuda.memory_allocated()/(1024**3):.2f} GiB)",
        flush=True,
    )

    # Zero-leakage calibration strictly on single image_1 inputs
    calib_items = run_benchmark.select_stratified_items(all_official, per_cat=10, seed=args.seed + 999)
    calib_imgs = [it.ensure_decoded()[0] for it in calib_items]
    ll_tau = diff_signals.calibrate_null_thresholds(calib_imgs)
    prober = internvl_adapter.InternVL35ViTProber(model, processor)
    vit_tau = vit_probing.calibrate_vit_null_thresholds(prober, calib_imgs[:40])
    for it in calib_items:
        it.release_images()
    del calib_imgs
    print(f"[Calib] LowLevel={ll_tau}", flush=True)
    print(f"[Calib] InternViT={vit_tau}", flush=True)

    run_jsonl = env_config.RUNS_DIR / f"{args.run_name}.jsonl"
    probe_jsonl = env_config.RUNS_DIR / f"{args.run_name}_vit_probe.jsonl"
    done_keys: set[str] = set()
    if run_jsonl.exists():
        for l in run_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_keys.add(f"{r['suite']}::{r['method']}::{r['id']}")
        print(f"[Resume] Found {len(done_keys)} cached evaluations.", flush=True)

    probed_ids: set[str] = set()
    probe_records: list[dict] = []
    if probe_jsonl.exists():
        for l in probe_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                pr = json.loads(l)
                probed_ids.add(f"{pr['suite']}::{pr['id']}")
                probe_records.append(pr)

    all_eval_items = official_eval + tn_suite + jit_neg_suite + jit_chg_suite

    with run_jsonl.open("a", encoding="utf-8") as fout, probe_jsonl.open("a", encoding="utf-8") as fprobe:
        for idx, item in enumerate(all_eval_items, start=1):
            pending = [m for m in args.methods if f"{item.suite}::{m}::{item.id}" not in done_keys]
            need_probe = f"{item.suite}::{item.id}" not in probed_ids
            if not pending and not need_probe:
                continue

            item.ensure_decoded()
            assert item.image_1 is not None and item.image_2 is not None
            ll_sig = diff_signals.extract_low_level_signals(item.image_1, item.image_2)
            vit_res = prober.probe_pair(item.image_1, item.image_2)

            if need_probe:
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

            for m in pending:
                t_m = time.time()
                msgs, meta = run_benchmark.build_messages_for_method(
                    m, item, ll_sig, ll_tau, vit_res, vit_tau
                )
                pred, raw_ans, probs = internvl_adapter.run_single_internvl_choice(
                    model, processor, msgs, choice_token_ids
                )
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
                print(
                    f"[InternVL3.5 Progress] {idx}/{len(all_eval_items)} | elapsed={(time.time()-t_start)/60:.1f}m | peak_VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GiB",
                    flush=True,
                )

    if probe_records:
        run_benchmark.plot_vit_probe(
            probe_records,
            out_png=env_config.FIGURES_DIR / f"{args.run_name}_vit_layer_survival.png",
            out_json=env_config.AUDITS_DIR / f"{args.run_name}_vit_layer_probe.json",
            encoder_label="InternViT-300M Stage (Blocks 0-23 + PixelShuffle/MLP)",
            last_stage_label="Proj",
            deepstack_stages=(),
        )
    summary = run_benchmark.summarize_jsonl(run_jsonl)
    summary_path = env_config.AUDITS_DIR / f"{args.run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== INTERNVL3.5 SUMMARY ({summary_path}) ===")
    for k, v in summary.items():
        print(
            f"  {k:38s} | N={v['n']:4d} | Acc={v['accuracy']:5.2f}% {v['ci95_pair_clustered']} "
            f"| Sem={str(v['semantic_micro']):>5s}% | Low={str(v['low_level_micro']):>5s}% "
            f"| NoDiffPick={v['picked_no_diff_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
