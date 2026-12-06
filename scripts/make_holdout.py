"""Untouched test set from BDD100K train images that no partition has ever used (ADR-040 A13). CPU only.

Every configuration was chosen on the full val split (9,905 images), so a split of val cannot remove that
selection. Train images outside every saved partition manifest were never seen in training nor used to pick a
configuration. Pool = train frames holding at least one target class (as `prepare_bdd100k.py` keeps them),
minus the union of `client_assignments` of the manifests under --manifests; a seeded sample of --n images.
`s0_iid_seed42` is skipped by default: it deals out the whole train split and was used only by the YOLOv8n
runs of G3/G4, never by a YOLO11 model or a YOLO11 configuration choice.

    python scripts/make_holdout.py \
        --ann bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json
"""
from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import yaml

from src.data.bdd100k import TARGET_CLASSES, filter_target_classes, load_bdd100k_annotations

ROOT = Path(__file__).resolve().parents[1]


def used_images(manifest_dir: Path, skip: set[str]) -> tuple[set[str], list[str]]:
    used: set[str] = set()
    ids: list[str] = []
    for f in sorted(manifest_dir.glob("*.yaml")):
        m = yaml.safe_load(f.read_text(encoding="utf-8"))
        if m.get("partition_id") in skip:
            continue
        ids.append(str(m.get("partition_id")))
        for names in (m.get("client_assignments") or {}).values():
            used.update(names)
    return used, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=Path, required=True, help="BDD100K train label JSON")
    ap.add_argument("--manifests", type=Path, default=ROOT / "artifacts" / "results" / "partitions")
    ap.add_argument("--skip", nargs="*", default=["s0_iid_seed42"], help="partition ids not excluded")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "holdout" / "bdd_train_holdout_v1.txt")
    args = ap.parse_args()

    frames = filter_target_classes(load_bdd100k_annotations(args.ann))
    used, manifest_ids = used_images(args.manifests, set(args.skip))
    pool = sorted(f["name"] for f in frames if f["name"] not in used)
    if len(pool) < args.n:
        raise SystemExit(f"pool has {len(pool)} images, fewer than --n {args.n}")
    picked = sorted(random.Random(args.seed).sample(pool, args.n))

    boxes = {c: 0 for c in TARGET_CLASSES}
    images = {c: 0 for c in TARGET_CLASSES}
    by_name = {f["name"]: f for f in frames}
    for name in picked:
        cats = [lb["category"] for lb in by_name[name]["labels"]]
        for c in TARGET_CLASSES:
            boxes[c] += cats.count(c)
            images[c] += c in cats

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(picked) + "\n", encoding="utf-8")
    meta = {
        "holdout_id": args.out.stem,
        "source": str(args.ann.name),
        "seed": args.seed,
        "n_images": len(picked),
        "pool_size": len(pool),
        "train_frames_with_target_class": len(frames),
        "excluded_used_images": len(used),
        "excluded_partitions": manifest_ids,
        "not_excluded": list(args.skip),
        "boxes_per_class": boxes,
        "images_per_class": images,
        "list_sha12": hashlib.sha256(args.out.read_bytes()).hexdigest()[:12],
    }
    args.out.with_suffix(".yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump(meta, sort_keys=False))


if __name__ == "__main__":
    main()
