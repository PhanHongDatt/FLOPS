"""Collect the light result files of every Kaggle session into artifacts/results/.

    python scripts/collect_results.py            # kaggle/output -> artifacts/results

Copies per run: config, environment, metrics, round/per-class/fit metrics, aggregation trace, README, run.log.
Partition manifests are stored once per content hash. Session logs and diagnostic exports (csv/json/md/yaml/png
up to MAX_DIAG_MB) are copied too. Checkpoints (.npz/.pt), labels, images and zips stay in kaggle/output.
Builds summary tables with the registry status of each session; nothing is filtered out (CLAUDE.md section 20).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN_FILES = ["config.yaml", "environment.json", "eval_protocol.json", "metrics.csv", "per_class_metrics.csv",
             "round_metrics.csv", "fit_metrics.csv", "aggregation_trace.yaml", "README.md", "run.log",
             "mlflow_run.json"]
DIAG_EXT = {".csv", ".json", ".md", ".yaml", ".png", ".log"}
MAX_DIAG_MB = 5
CLASSES = ["car", "bus", "truck", "motorcycle"]
RUN_RE = re.compile(r"^(?P<arm>.+?)_(?P<run_class>smoke|feasibility|main)_seed(?P<seed>\d+)_(?P<part>.+)$")


KERNEL_RE = re.compile(r"[\w-]+/(flops-[\w-]+)(?:\s+(v\d+))?")
# local folders that hold an earlier kernel version than the session's latest download
FOLDER_VERSION = {"s8c_g_v1_invalid": ("s8c_g", "v1")}


def session_meta() -> dict[str, dict]:
    """session id -> slug from sessions.yaml and every registry entry whose kaggle_kernel names that slug."""
    sessions = yaml.safe_load((ROOT / "kaggle" / "sessions.yaml").read_text(encoding="utf-8"))["sessions"]
    registry = yaml.safe_load((ROOT / "research" / "experiment_registry" / "registry.yaml").read_text(encoding="utf-8"))
    by_slug: dict[str, list[tuple[str, dict]]] = {}
    for e in registry.get("experiments", []):
        # "owner/slug v2", or "a (part 1), b (part 2)"; several entries (one per arm) can share a session
        for slug, ver in KERNEL_RE.findall(str(e.get("kaggle_kernel", ""))):
            by_slug.setdefault(slug, []).append((ver, e))
    return {sid: {"slug": s.get("slug", ""), "entries": by_slug.get(s.get("slug", ""), [])}
            for sid, s in sessions.items()}


def pick_version(entries: list[tuple[str, dict]], version: str | None) -> list[dict]:
    """Entries of the requested kernel version, else of the latest one (the folder holds the latest download)."""
    vers = {v for v, _ in entries if v}
    want = version or (max(vers, key=lambda v: int(v[1:])) if len(vers) > 1 else None)
    return [e for v, e in entries if want is None or v in (want, "")]


def match_entries(entries: list[dict], arm: str, seed: int | None) -> list[dict]:
    """The registry entries of one run: same seed and the arm name (without the size tag) in the id or method."""
    if len(entries) <= 1:
        return entries
    base = re.sub(r"(m960|i960|m|s)$", "", arm)
    hit = [e for e in entries if str(e.get("seed")) == str(seed)
           and re.search(rf"(^|[-_ ]){re.escape(base)}([-_ ]|$)", f"{e.get('id', '')} {e.get('method', '')}")]
    return hit or entries


def registry_cols(entries: list[dict]) -> dict:
    """Status, ids and any recorded deviation, so an invalid run is visible next to its numbers."""
    return {"registry_status": " | ".join(sorted({str(e.get("status", "")) for e in entries})),
            "registry_id": " | ".join(e.get("id", "") for e in entries),
            "registry_deviation": " | ".join(str(e["deviation"]).replace("\n", " ") for e in entries if e.get("deviation"))}


def session_id(folder: str, meta: dict) -> tuple[str, str | None]:
    """Local folders use a _g suffix for goshihayashi downloads; FOLDER_VERSION names earlier kernel versions."""
    if folder in FOLDER_VERSION:
        return FOLDER_VERSION[folder]
    for cand in (folder, re.sub(r"_g$", "", folder)):
        if cand in meta:
            return cand, None
    return folder, None


def copy_run(run: Path, dest: Path, parts: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    for f in RUN_FILES:
        if (run / f).is_file():
            shutil.copy2(run / f, dest / f)
    pm, part_hash = run / "partition_manifest.yaml", ""
    if pm.is_file():
        part_hash = hashlib.sha256(pm.read_bytes()).hexdigest()[:12]
        target = parts / f"{part_hash}.yaml"
        if not target.exists():
            shutil.copy2(pm, target)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) if (run / "config.yaml").is_file() else {}
    m = RUN_RE.match(run.name)
    return {"run": run.name, "arm": m["arm"] if m else run.name, "run_class": m["run_class"] if m else "",
            "seed": int(m["seed"]) if m else None, "partition": m["part"] if m else "",
            "model": cfg.get("model", {}).get("name", ""), "imgsz": cfg.get("model", {}).get("image_size"),
            "num_clients": cfg.get("federated", {}).get("num_clients"),
            "num_rounds": cfg.get("federated", {}).get("num_rounds"), "partition_sha12": part_hash}


def run_scores(run: Path) -> tuple[dict, pd.DataFrame | None]:
    p = run / "round_metrics.csv"
    if not p.is_file():
        return {"last_round": None}, None
    df = pd.read_csv(p)
    df = df.set_index("round")
    ap = [f"AP50_{c}" for c in CLASSES] + ["mAP50", "mAP50-95"]
    ap = [c for c in ap if c in df.columns]
    row = {"last_round": int(df.index.max()), "rounds_evaluated": " ".join(str(r) for r in df.index)}
    have = [r for r in (10, 20) if r in df.index]
    if len(have) == 2:
        row.update({f"{c}_mean_r10_r20": round(df.loc[have, c].mean(), 4) for c in ap})
    last = df.loc[df.index.max()]
    row.update({f"{c}_last": round(last[c], 4) for c in ap})
    for c in CLASSES:
        for k in ("precision", "recall"):
            if f"{k}_{c}" in df.columns:
                row[f"{k}_{c}_last"] = round(last[f"{k}_{c}"], 4)
    return row, df.reset_index()


def copy_diagnostics(src: Path, dest: Path) -> int:
    n = 0
    for f in src.rglob("*"):
        if f.is_file() and f.suffix.lower() in DIAG_EXT and f.stat().st_size <= MAX_DIAG_MB * 1e6:
            if "artifacts" in f.relative_to(src).parts:   # run folders are copied by copy_run
                continue
            t = dest / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "kaggle" / "output")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "results")
    a = ap.parse_args()
    meta = session_meta()
    parts = a.out / "partitions"
    parts.mkdir(parents=True, exist_ok=True)
    rows, rounds, sess_rows = [], [], []
    for folder in sorted(p for p in a.src.iterdir() if p.is_dir() and re.match(r"s\d", p.name)):
        sid, version = session_id(folder.name, meta)
        m = meta.get(sid, {})
        entries = pick_version(m.get("entries", []), version)
        sdest = a.out / "sessions" / folder.name
        sdest.mkdir(parents=True, exist_ok=True)
        for log in folder.glob("*.log"):
            shutil.copy2(log, sdest / log.name)
        n_diag = copy_diagnostics(folder / "flops_export", sdest / "diagnostics") if (folder / "flops_export").is_dir() else 0
        if (folder / "report").is_dir():
            n_diag += copy_diagnostics(folder / "report", sdest / "report")
        runs = sorted({p.parent for p in folder.glob("**/artifacts/runs/*/config.yaml")})
        for run in runs:
            info = copy_run(run, sdest / "runs" / run.name, parts)
            score, df = run_scores(run)
            reg = registry_cols(match_entries(entries, info["arm"], info["seed"]))
            rows.append({"session": folder.name, "session_id": sid, **info, **score, **reg})
            if df is not None:
                rounds.append(df.assign(session=folder.name, run=run.name, arm=info["arm"], seed=info["seed"],
                                        partition=info["partition"]))
        sess_rows.append({"session": folder.name, "session_id": sid, "slug": m.get("slug", ""), "runs": len(runs),
                          "diagnostic_files": n_diag, **registry_cols(entries),
                          "gate": " | ".join(sorted({str(e.get("gate", "")) for e in entries})),
                          "registry_result": " | ".join(str(e["result"]) for e in entries if e.get("result"))})
    summ = a.out / "summary"
    summ.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summ / "runs_summary.csv", index=False)
    pd.DataFrame(sess_rows).to_csv(summ / "sessions.csv", index=False)
    if rounds:
        lead = ["session", "run", "arm", "seed", "partition", "round"]
        r = pd.concat(rounds, ignore_index=True)
        r[lead + [c for c in r.columns if c not in lead]].to_csv(summ / "round_metrics_all.csv", index=False)
    print(f"{len(sess_rows)} sessions, {len(rows)} runs, {len(list(parts.iterdir()))} partitions -> {a.out}")


if __name__ == "__main__":
    main()
