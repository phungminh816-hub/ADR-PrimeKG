"""Inspect PrimeKG raw kg.csv or processed subgraph statistics and plot distributions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from train.utils import load_config, load_json, resolve_path, save_json, sha256_file

DEFAULT_SAVE_SENTINEL = "__DEFAULT__"


def analyze_raw_kg(cfg, verify_checksums=False):
    raw_csv = resolve_path(cfg["paths"]["raw_kg_csv"])
    manifest_path = resolve_path(cfg["paths"]["raw_manifest"])
    stats_path = resolve_path(cfg["paths"]["graph_stats_json"])

    if not raw_csv.is_file():
        raise FileNotFoundError(f"Raw kg.csv not found: {raw_csv}. Run 'python main.py download' first.")

    manifest = load_json(manifest_path) if manifest_path.is_file() else {}
    file_info = {"path": str(raw_csv), "bytes": raw_csv.stat().st_size, "recorded_sha256": manifest.get("sha256")}
    if verify_checksums:
        actual = sha256_file(raw_csv)
        file_info["sha256"] = actual
        file_info["matches_manifest"] = actual == manifest.get("sha256") if manifest.get("sha256") else None

    if stats_path.is_file():
        stats = load_json(stats_path)
        return {"resource": "PrimeKG", "source": file_info, "processed_graph": stats}

    # Lightweight streaming scan when build-graph hasn't been run yet
    allowed_types = set(cfg["graph"]["allowed_node_types"])
    allowed_rels = set(cfg["graph"]["allowed_relations"])
    rel_counts = Counter()
    all_rel_counts = Counter()
    total_rows = 0
    for chunk in pd.read_csv(raw_csv, usecols=["relation", "x_type", "y_type"], dtype=str, chunksize=500_000):
        total_rows += len(chunk)
        all_rel_counts.update(chunk["relation"].value_counts().to_dict())
        sub = chunk[chunk["relation"].isin(allowed_rels) & chunk["x_type"].isin(allowed_types) & chunk["y_type"].isin(allowed_types)]
        rel_counts.update(sub["relation"].value_counts().to_dict())

    return {
        "resource": "PrimeKG",
        "source": file_info,
        "raw_rows_total": total_rows,
        "raw_relation_counts": dict(all_rel_counts),
        "filtered_relation_row_counts": dict(rel_counts),
    }


def run_analyze(cfg, verify_checksums=False, output=None, plot=False, save_plot=None):
    report = analyze_raw_kg(cfg, verify_checksums=verify_checksums)

    if output:
        out_path = resolve_path(output)
        save_json(out_path, report)
        print(f"Saved: {out_path}")
    elif not plot and not save_plot:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif verify_checksums:
        src = report.get("source", {})
        print(f"SHA-256 ({src.get('path')}): {src.get('sha256')} | matches_manifest={src.get('matches_manifest')}")

    if plot or save_plot:
        from data.plot_data import show_or_save_kg_balance

        if save_plot == DEFAULT_SAVE_SENTINEL:
            resolved_plot_path = resolve_path(cfg["paths"]["plots_dir"]) / "primekg_subgraph_balance.png"
        elif save_plot is not None:
            resolved_plot_path = resolve_path(save_plot)
        else:
            resolved_plot_path = None
        show_or_save_kg_balance(cfg, report, save_path=resolved_plot_path)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--verify-checksums", action="store_true", help="Verify SHA-256 of data/raw/kg.csv against source.json")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--plot", action="store_true", help="Display PrimeKG node/edge/ADR degree charts")
    parser.add_argument(
        "--save-plot",
        nargs="?",
        const=DEFAULT_SAVE_SENTINEL,
        help="Save plot PNG (defaults to metric/plots/primekg_subgraph_balance.png if path omitted)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_analyze(
        cfg,
        verify_checksums=args.verify_checksums,
        output=args.output,
        plot=args.plot,
        save_plot=args.save_plot,
    )


if __name__ == "__main__":
    main()
