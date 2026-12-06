# %% [markdown]
# # FLOPS — Notebook 12: ADR-040 A13, untouched test set and A0clr01 diagnostics (no training)
#
# H: 8,000 BDD100K train images outside every YOLO11 partition (configs/holdout/bdd_train_holdout_v1.txt,
# scripts/make_holdout.py), never trained on nor used to choose a configuration. eval_size_split at 960 px,
# rounds 10 and 20, with per-detection dumps, for A0c, A0clr01, P4t1 (3 seeds x missing / ideal).
# M: A0clr01 on the val split, round 20: PR dumps and D1 (multi-label), as s40d did for A0c.
# Two lanes, one per T4.

# ## Cell 1 — Environment restore


# %%
import subprocess
import sys
import time
from pathlib import Path

SESSION_T0 = time.time()

REPO_ROOT = Path("/kaggle/working/FLOPS")
if not REPO_ROOT.exists():
    raise RuntimeError(f"REPO_ROOT {REPO_ROOT} missing.")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

subprocess.check_call([
    sys.executable, "-m", "pip", "uninstall", "-q", "-y",
    "tensorflow", "tensorflow-cpu", "keras", "tf-keras",
    "torchaudio",  # Kaggle ships 2.10 built for torch 2.10; unused here, would mismatch 2.7.1
])
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "torch==2.7.1", "torchvision==0.22.1",  # ADR-002-A2
    "--index-url", "https://download.pytorch.org/whl/cu128",
])
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "ultralytics==8.3.253", "flwr==1.21.0",
    "mlflow>=2.0,<3.0", "protobuf>=3.20,<5.0",   # ADR-002-A1
    "pandas>=2.2,<3.0", "PyYAML>=6.0", "scipy>=1.13,<2.0",
    "opencv-python-headless>=4.9,<5.0",
])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO_ROOT)])

import torch
assert torch.cuda.is_available(), "CUDA required."
print(f"GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")



# %% [markdown]
# ## Cell 2 — Data, holdout view, checkpoints, two lanes

# %%
import os
import threading
import zipfile

import yaml

from src.utils.kaggle_finalize import finalize_outputs
from src.utils.kaggle_paths import find_bdd100k_root
from src.utils.proc import run_logged

WORK = Path("/kaggle/working")
DATA_TMP = Path("/kaggle/tmp/data")
YOLO_ROOT = DATA_TMP / "bdd100k_yolo"
OUT = WORK / "flops_export" / "holdout"
LOGS = OUT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
if not (YOLO_ROOT / "data.yaml").exists():
    subprocess.check_call([sys.executable, str(REPO_ROOT / "scripts" / "prepare_bdd100k.py"),
                           "--data-root", str(find_bdd100k_root()), "--output-root", str(YOLO_ROOT)])
DATA_YAML = YOLO_ROOT / "data.yaml"

# Holdout view: links into images/train and labels/train; eval_size_split finds labels by images -> labels.
HOLD = "holdout_v1"
names = [n for n in (REPO_ROOT / "configs" / "holdout" / "bdd_train_holdout_v1.txt").read_text().split() if n]
img_dir, lbl_dir = YOLO_ROOT / "images" / HOLD, YOLO_ROOT / "labels" / HOLD
img_dir.mkdir(parents=True, exist_ok=True)
lbl_dir.mkdir(parents=True, exist_ok=True)
missing = []
for n in names:
    src_img = YOLO_ROOT / "images" / "train" / n
    if not src_img.exists():
        missing.append(n)
        continue
    for s, d in ((src_img, img_dir / n), (YOLO_ROOT / "labels" / "train" / (Path(n).stem + ".txt"),
                                          lbl_dir / (Path(n).stem + ".txt"))):
        if s.exists() and not d.exists():
            os.symlink(os.path.realpath(s), d)
print(f"holdout: {len(names) - len(missing)} of {len(names)} images linked; missing: {missing[:5]}")
data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
HOLD_YAML = YOLO_ROOT / "data_holdout_v1.yaml"
HOLD_YAML.write_text(yaml.safe_dump({**data, "path": str(YOLO_ROOT), "val": f"images/{HOLD}"}), encoding="utf-8")
(OUT / "holdout_images.txt").write_text("\n".join(sorted(p.name for p in img_dir.iterdir())) + "\n")

CKPTS = Path("/kaggle/input")


def size_root(tag: str) -> Path:
    """The y11m folder of the checkpoint dataset, whether Kaggle kept it as a folder or a zip."""
    for d in CKPTS.glob(f"**/{tag}"):
        if d.is_dir() and any(d.glob("**/environment.json")):
            return d
    for z in CKPTS.glob(f"**/{tag}.zip"):
        dest = DATA_TMP / "ckpt" / tag
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        return dest
    raise FileNotFoundError(f"no {tag} folder or zip under {CKPTS}")


Y11M = size_root("y11m")
print("runs:", sorted(p.parent.name for p in Y11M.glob("**/environment.json")))
AE, SS = str(REPO_ROOT / "scripts" / "analyze_errors.py"), str(REPO_ROOT / "scripts" / "eval_size_split.py")


def ss(dev: int, data_yaml: Path, include: str, rounds: list[int], name: str, dump: str) -> tuple[str, list[str]]:
    return name, [sys.executable, SS, "--data-yaml", str(data_yaml), "--roots", str(Y11M),
                  "--rounds", *map(str, rounds), "--weights", "coco:yolo11m.pt", "--include", include,
                  "--imgsz", "960", "--device", str(dev), "--dump", str(OUT / dump), "--out", str(OUT / f"{name}.csv"),
                  "--extract-to", str(DATA_TMP / f"x_{name}")]


def d1(dev: int, root: Path, name: str) -> tuple[str, list[str]]:
    """D1 at conf 0.25 with multi-label NMS (the global evaluator), round 20, as s40d."""
    return name, [sys.executable, AE, "--data-yaml", str(DATA_YAML), "--roots", str(root), "--round", "20",
                  "--targets", "bus", "truck", "--imgsz", "960", "--weights", "coco:yolo11m.pt", "--batch", "16",
                  "--device", str(dev), "--out", str(OUT / f"{name}.csv"), "--extract-to", str(DATA_TMP / f"x_{name}"),
                  "--multi-label"]


# analyze_errors takes roots, not an include filter: a writable root holding links to the A0clr01 runs only
A0LR = DATA_TMP / "a0clr01_runs"
A0LR.mkdir(parents=True, exist_ok=True)
for run in Y11M.iterdir():
    if run.name.startswith("A0clr01m960_") and not (A0LR / run.name).exists():
        os.symlink(run, A0LR / run.name, target_is_directory=True)

LANES = {
    0: [ss(0, DATA_YAML, "A0clr01m960", [20], "ss_a0clr01_val_r20", "dumps_val"),
        d1(0, A0LR, "d1_a0clr01_r20_ml"),
        ss(0, HOLD_YAML, "A0cm960", [10, 20], "hold_a0c", "dumps_holdout")],
    1: [ss(1, HOLD_YAML, "A0clr01m960", [10, 20], "hold_a0clr01", "dumps_holdout"),
        ss(1, HOLD_YAML, "P4t1m960", [10, 20], "hold_p4t1", "dumps_holdout")],
}
from src.data.coco_view import ensure_coco_root
ensure_coco_root(YOLO_ROOT)   # built once here: the two lanes would otherwise race to create it
status: dict[str, str] = {}
lock = threading.Lock()


def lane(steps: list[tuple[str, list[str]]]) -> None:
    for name, cmd in steps:
        try:   # one failed step must not cost the others
            run_logged(cmd, LOGS / f"{name}.log", timeout=6 * 3600, stall_timeout=3600, watch_dir=OUT)
            status[name] = "completed"
        except Exception as exc:
            status[name] = f"failed: {exc}"
        with lock:
            print(name, status[name], "| packed:", finalize_outputs(WORK, drop=False))


threads = [threading.Thread(target=lane, args=(steps,)) for steps in LANES.values()]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(status, f"{(time.time() - SESSION_T0) / 3600:.2f} h")
print("packed:", finalize_outputs(WORK, drop=False))
