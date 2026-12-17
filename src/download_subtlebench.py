"""Download a deterministic 400-pair multi-domain subset of KRAFTON/VLM-SubtleBench (val split) onto F:."""
from __future__ import annotations

import concurrent.futures
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_config  # noqa: E402

SUBTLE_DIR = env_config.DATA_DIR / "vlm_subtlebench"
IMG_DIR = SUBTLE_DIR / "images"
VAL_URL = "https://huggingface.co/datasets/KRAFTON/VLM-SubtleBench/resolve/main/data/val.jsonl"


def _download_one(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 256:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vlm-spot-the-difference/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) > 256:
                dest.write_bytes(data)
                return True
        except Exception:
            if attempt == 2:
                return False
    return False


def main() -> None:
    SUBTLE_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    raw_val = SUBTLE_DIR / "val.jsonl"
    if not raw_val.exists():
        print(f"Downloading {VAL_URL}...", flush=True)
        raw_val.write_bytes(urllib.request.urlopen(VAL_URL, timeout=30).read())

    rows = [json.loads(l) for l in raw_val.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Exclude medical (MIMIC-CXR images require PhysioNet license and are omitted from HF repo)
    public_rows = [r for r in rows if r.get("domain") != "medical" and str(r.get("image_1", "")).startswith("http")]

    rng = random.Random(42)
    by_domain: dict[str, list[dict]] = {}
    for r in public_rows:
        by_domain.setdefault(r["domain"], []).append(r)

    # All industrial (82) + all aerial (67) + 151 stratified natural + 100 stratified synthetic = 400
    selected: list[dict] = []
    selected.extend(by_domain.get("industrial", []))
    selected.extend(by_domain.get("aerial", []))

    for dom, target_n in [("natural", 151), ("synthetic", 100)]:
        pool = by_domain.get(dom, [])
        by_cat: dict[str, list[dict]] = {}
        for r in pool:
            by_cat.setdefault(r["category"], []).append(r)
        cats = sorted(by_cat.keys())
        for c in cats:
            rng.shuffle(by_cat[c])
        picked_dom: list[dict] = []
        idx = 0
        while len(picked_dom) < min(target_n, len(pool)):
            progressed = False
            for c in cats:
                if idx < len(by_cat[c]) and len(picked_dom) < target_n:
                    picked_dom.append(by_cat[c][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        selected.extend(picked_dom)

    print(f"Selected {len(selected)} multi-domain pairs. Downloading images to {IMG_DIR}...", flush=True)
    tasks: list[tuple[str, Path]] = []
    manifest_rows: list[dict] = []
    letters = ["A", "B", "C", "D", "E"]

    for i, r in enumerate(selected):
        sid = f"sb_{i:04d}_{r['domain']}_{r['category']}"
        ext1 = Path(r["image_1"]).suffix or ".png"
        ext2 = Path(r["image_2"]).suffix or ".png"
        p1 = IMG_DIR / f"{sid}_1{ext1}"
        p2 = IMG_DIR / f"{sid}_2{ext2}"
        tasks.append((r["image_1"], p1))
        tasks.append((r["image_2"], p2))

        opts_list = [r["answer"]] + list(r["distractors"])
        assert 2 <= len(opts_list) <= 5
        rng_item = random.Random(1000 + i)
        rng_item.shuffle(opts_list)
        gt_idx = opts_list.index(r["answer"])
        choices = {letters[j]: opts_list[j] for j in range(len(opts_list))}
        manifest_rows.append(
            {
                "id": sid,
                "domain": r["domain"],
                "category": r["category"],
                "source": r.get("source", ""),
                "question": r["question"],
                "choices": choices,
                "ground_truth": letters[gt_idx],
                "image_1_path": str(p1),
                "image_2_path": str(p2),
            }
        )

    ok_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_download_one, u, d) for u, d in tasks]
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                ok_count += 1

    valid_manifest = [
        m for m in manifest_rows if Path(m["image_1_path"]).exists() and Path(m["image_2_path"]).exists()
    ]
    manifest_path = SUBTLE_DIR / "manifest_400.jsonl"
    manifest_path.write_text("\n".join(json.dumps(m) for m in valid_manifest) + "\n", encoding="utf-8")

    dom_counts: dict[str, int] = {}
    for m in valid_manifest:
        dom_counts[m["domain"]] = dom_counts.get(m["domain"], 0) + 1
    total_mb = sum(p.stat().st_size for p in IMG_DIR.glob("*") if p.is_file()) / (1024 * 1024)
    print(f"DONE: {len(valid_manifest)}/{len(selected)} valid pairs ({ok_count}/{len(tasks)} files, {total_mb:.1f} MiB). Domains: {dom_counts}", flush=True)


if __name__ == "__main__":
    main()
