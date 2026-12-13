"""Phase 2.1: Download PrimeKG (kg.csv) via PyTDC and record SHA-256 provenance."""

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

from train.utils import load_config, load_json, resolve_path, save_json, sha256_file


def _locate_downloaded_kg(raw_dir, target_csv):
    if target_csv.is_file() and target_csv.stat().st_size > 0:
        return target_csv
    candidates = sorted(
        list(raw_dir.rglob("kg.csv"))
        + list(raw_dir.rglob("primekg.tab"))
        + list(raw_dir.rglob("*.csv"))
        + list(raw_dir.rglob("*.tab")),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"PrimeKG download completed, but no CSV/TAB file was found in {raw_dir}")
    found = candidates[0]
    if found.resolve() != target_csv.resolve():
        shutil.move(str(found), str(target_csv))
    return target_csv


def download_primekg(cfg, force=False):
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    target_csv = resolve_path(cfg["paths"]["raw_kg_csv"])
    manifest_path = resolve_path(cfg["paths"]["raw_manifest"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    if target_csv.is_file() and manifest_path.is_file() and not force:
        manifest = load_json(manifest_path)
        actual_sha = sha256_file(target_csv)
        expected_sha = manifest.get("sha256")
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"Existing {target_csv} failed SHA-256 check "
                f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...). Re-run with --force."
            )
        print(f"Already downloaded & verified: {target_csv} (sha256={actual_sha[:16]}...)")
        return target_csv

    if force and target_csv.exists():
        target_csv.unlink()

    if not (raw_dir / "primekg.tab").is_file() or force:
        from tdc.resource import PrimeKG

        print(f"Downloading PrimeKG via PyTDC into {raw_dir} ...")
        PrimeKG(path=str(raw_dir))

    csv_path = _locate_downloaded_kg(raw_dir, target_csv)
    size_bytes = csv_path.stat().st_size
    digest = sha256_file(csv_path)

    try:
        rel_file = csv_path.resolve().relative_to(resolve_path(".")).as_posix()
    except ValueError:
        rel_file = csv_path.as_posix()

    manifest = {
        "resource": "PrimeKG (PyTDC tdc.resource.PrimeKG)",
        "file": rel_file,
        "bytes": size_bytes,
        "sha256": digest,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(manifest_path, manifest)
    print(f"Saved: {csv_path} ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"Manifest written: {manifest_path} (sha256={digest})")
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download kg.csv even if already present")
    args = parser.parse_args()
    cfg = load_config(args.config)
    download_primekg(cfg, force=args.force)


if __name__ == "__main__":
    main()
