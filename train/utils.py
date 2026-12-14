import hashlib
import importlib.metadata
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def resolve_path(path_value):
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def relative_path(path_value):
    path = Path(path_value).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_config(config_path=None):
    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path, chunk_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_device(preference="auto"):
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config/CLI, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if preference == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_run_dir(runs_dir, tag, seed, config):
    runs_dir = resolve_path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = runs_dir / f"{tag}_{stamp}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "config.json", config)
    versions = {}
    for pkg in ("torch", "torch-geometric", "numpy", "pandas", "scikit-learn", "pyyaml"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    save_json(
        run_dir / "metadata.json",
        {"tag": tag, "created_at_utc": stamp, "versions": versions, "status": "running"},
    )
    return run_dir


def finish_run(run_dir):
    meta_path = Path(run_dir) / "metadata.json"
    meta = load_json(meta_path)
    meta["status"] = "complete"
    save_json(meta_path, meta)


def resolve_run_dir(run_arg, runs_dir):
    candidate = Path(run_arg)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        rooted = ROOT / candidate
        if rooted.exists():
            return rooted
    in_runs = resolve_path(runs_dir) / str(run_arg)
    if in_runs.exists():
        return in_runs
    return candidate


def find_latest_run(runs_dir):
    runs_dir = resolve_path(runs_dir)
    if not runs_dir.exists():
        return None
    for meta_path in sorted(runs_dir.glob("*/metadata.json"), reverse=True):
        if load_json(meta_path).get("status") == "complete":
            return meta_path.parent
    return None


def list_runs(runs_dir):
    runs_dir = resolve_path(runs_dir)
    if not runs_dir.exists():
        return []
    records = []
    for meta_path in sorted(runs_dir.glob("*/metadata.json"), reverse=True):
        rdir = meta_path.parent
        meta = load_json(meta_path)
        summary = load_json(rdir / "summary.json") if (rdir / "summary.json").is_file() else {}
        tm = load_json(rdir / "test_metrics.json") if (rdir / "test_metrics.json").is_file() else {}
        p5 = tm.get("pair_metrics", {}).get("1:5") or (
            next(iter(tm["pair_metrics"].values())) if tm.get("pair_metrics") else {}
        )
        rk = tm.get("ranking_metrics", {})
        records.append({
            "name": rdir.name,
            "path": rdir,
            "status": meta.get("status", "unknown"),
            "created_at_utc": meta.get("created_at_utc", ""),
            "encoder": summary.get("encoder_type") or tm.get("encoder_type", "-"),
            "split_mode": summary.get("split_mode") or tm.get("split_mode", "-"),
            "loss": summary.get("loss_type") or tm.get("loss_type", "-"),
            "best_epoch": summary.get("best_epoch", tm.get("best_epoch")),
            "best_val_ap": summary.get("best_val_ap"),
            "test_roc_auc_1to5": p5.get("test_roc_auc"),
            "test_pr_auc_1to5": p5.get("test_pr_auc"),
            "test_f1_1to5": p5.get("test_f1"),
            "mrr": rk.get("mrr"),
            "hits10": rk.get("hits@10"),
        })
    return records
