"""Inspect PrimeKG raw kg.csv, processed subgraph statistics, raw-vs-filtered comparison, and plots."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from train.utils import ROOT, load_config, load_json, resolve_path, save_json, sha256_file

DEFAULT_SAVE_SENTINEL = "__DEFAULT__"


def _pct(part, whole):
    return round((100.0 * part / whole), 2) if whole else 0.0


def scan_raw_primekg(raw_csv, allowed_types, allowed_rels, chunksize=500_000):
    """Stream raw kg.csv to compute exact node/relation counts before and during schema filtering."""
    raw_node_sets = defaultdict(set)
    all_rel_counts = Counter()
    filtered_rel_counts = Counter()
    raw_rows_total = 0

    chunks = pd.read_csv(
        raw_csv,
        usecols=["relation", "x_id", "x_type", "y_id", "y_type"],
        dtype=str,
        chunksize=chunksize,
        keep_default_na=False,
    )
    for chunk in chunks:
        raw_rows_total += len(chunk)
        all_rel_counts.update(chunk["relation"].value_counts().to_dict())

        for ntype, ids in chunk.groupby("x_type", sort=False)["x_id"].unique().items():
            if ntype:
                raw_node_sets[ntype].update(x for x in ids if x)
        for ntype, ids in chunk.groupby("y_type", sort=False)["y_id"].unique().items():
            if ntype:
                raw_node_sets[ntype].update(y for y in ids if y)

        sub = chunk[
            chunk["relation"].isin(allowed_rels)
            & chunk["x_type"].isin(allowed_types)
            & chunk["y_type"].isin(allowed_types)
        ]
        if not sub.empty:
            filtered_rel_counts.update(sub["relation"].value_counts().to_dict())

    raw_node_counts = {
        nt: len(ids) for nt, ids in sorted(raw_node_sets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    }
    raw_relation_counts = {
        rel: int(cnt) for rel, cnt in sorted(all_rel_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }
    filtered_relation_row_counts = {
        rel: int(cnt) for rel, cnt in sorted(filtered_rel_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    return {
        "raw_rows_total": int(raw_rows_total),
        "raw_num_node_types": len(raw_node_counts),
        "raw_total_nodes": int(sum(raw_node_counts.values())),
        "raw_node_counts": raw_node_counts,
        "raw_num_relations": len(raw_relation_counts),
        "raw_relation_counts": raw_relation_counts,
        "filtered_relation_row_counts": filtered_relation_row_counts,
        "filtered_matched_rows_total": int(sum(filtered_relation_row_counts.values())),
    }


def build_raw_vs_filtered_comparison(raw_summary, processed_stats):
    """Build structured comparison metrics between raw PrimeKG and filtered HeteroData subgraph."""
    proc_nodes = processed_stats["node_counts"]
    proc_edges = {k.split(",")[1].strip(): int(v) for k, v in processed_stats["edge_counts"].items()}

    raw_rows = raw_summary["raw_rows_total"]
    matched_rows = raw_summary["filtered_matched_rows_total"]
    proc_total_nodes = int(processed_stats["total_nodes"])
    proc_total_edges = int(processed_stats["total_edges"])
    raw_total_nodes = raw_summary["raw_total_nodes"]

    per_node_type = {}
    for nt, raw_cnt in raw_summary["raw_node_counts"].items():
        filt_cnt = int(proc_nodes.get(nt, 0))
        per_node_type[nt] = {
            "raw_unique_nodes": raw_cnt,
            "filtered_nodes": filt_cnt,
            "retained_pct": _pct(filt_cnt, raw_cnt),
            "status": "kept" if nt in proc_nodes else "dropped",
        }

    per_relation = {}
    for rel, raw_cnt in raw_summary["raw_relation_counts"].items():
        matched_cnt = int(raw_summary["filtered_relation_row_counts"].get(rel, 0))
        filt_cnt = int(proc_edges.get(rel, 0))
        per_relation[rel] = {
            "raw_directed_rows": raw_cnt,
            "matched_rows": matched_cnt,
            "filtered_unique_edges": filt_cnt,
            "retained_edge_pct_of_raw_rows": _pct(filt_cnt, raw_cnt),
            "status": "kept" if rel in proc_edges else "dropped",
        }

    return {
        "summary": {
            "raw_node_types": raw_summary["raw_num_node_types"],
            "filtered_node_types": len(proc_nodes),
            "raw_relations": raw_summary["raw_num_relations"],
            "filtered_relations": len(proc_edges),
            "raw_unique_nodes": raw_total_nodes,
            "filtered_unique_nodes": proc_total_nodes,
            "node_retention_pct": _pct(proc_total_nodes, raw_total_nodes),
            "raw_directed_rows": raw_rows,
            "schema_matched_rows": matched_rows,
            "filtered_unique_edges": proc_total_edges,
            "matched_row_pct_of_raw": _pct(matched_rows, raw_rows),
            "edge_retention_pct_of_raw_rows": _pct(proc_total_edges, raw_rows),
            "dedup_ratio_pct_of_matched": _pct(proc_total_edges, matched_rows),
        },
        "per_node_type": per_node_type,
        "per_relation": per_relation,
    }


def analyze_raw_kg(cfg, verify_checksums=False, include_raw=False):
    raw_csv = resolve_path(cfg["paths"]["raw_kg_csv"])
    manifest_path = resolve_path(cfg["paths"]["raw_manifest"])
    stats_path = resolve_path(cfg["paths"]["graph_stats_json"])

    if not raw_csv.is_file():
        raise FileNotFoundError(f"Raw kg.csv not found: {raw_csv}. Run 'python main.py download' first.")

    manifest = load_json(manifest_path) if manifest_path.is_file() else {}
    try:
        display_path = raw_csv.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        display_path = raw_csv.as_posix()

    file_info = {
        "path": display_path,
        "bytes": raw_csv.stat().st_size,
        "recorded_sha256": manifest.get("sha256"),
    }
    if verify_checksums:
        actual = sha256_file(raw_csv)
        file_info["sha256"] = actual
        file_info["matches_manifest"] = actual == manifest.get("sha256") if manifest.get("sha256") else None

    report = {"resource": "PrimeKG", "source": file_info}

    has_processed = stats_path.is_file()
    if has_processed:
        report["processed_graph"] = load_json(stats_path)

    if include_raw or not has_processed:
        allowed_types = set(cfg["graph"]["allowed_node_types"])
        allowed_rels = set(cfg["graph"]["allowed_relations"])
        report["raw_primekg"] = scan_raw_primekg(raw_csv, allowed_types, allowed_rels)
        if has_processed:
            report["comparison"] = build_raw_vs_filtered_comparison(
                report["raw_primekg"], report["processed_graph"]
            )

    return report


def _print_comparison_summary(report):
    if "comparison" in report:
        s = report["comparison"]["summary"]
        print("\n=== PrimeKG Input Data Comparison (Raw vs Filtered Subgraph) ===")
        print(f"Node types : {s['raw_node_types']} raw -> {s['filtered_node_types']} filtered")
        print(f"Relations  : {s['raw_relations']} raw -> {s['filtered_relations']} filtered")
        print(
            f"Nodes      : {s['raw_unique_nodes']:,} raw unique -> {s['filtered_unique_nodes']:,} filtered "
            f"({s['node_retention_pct']:.2f}% retained)"
        )
        print(
            f"Rows/Edges : {s['raw_directed_rows']:,} raw rows -> {s['schema_matched_rows']:,} matched rows "
            f"({s['matched_row_pct_of_raw']:.2f}%) -> {s['filtered_unique_edges']:,} unique edges "
            f"({s['edge_retention_pct_of_raw_rows']:.2f}% of raw)"
        )
    elif "raw_primekg" in report:
        r = report["raw_primekg"]
        print("\n=== Raw PrimeKG Scan Summary ===")
        print(f"Raw rows   : {r['raw_rows_total']:,}")
        print(f"Node types : {r['raw_num_node_types']} ({r['raw_total_nodes']:,} unique nodes)")
        print(f"Relations  : {r['raw_num_relations']} ({r['filtered_matched_rows_total']:,} rows match target schema)")


def run_analyze(cfg, verify_checksums=False, include_raw=False, output=None, plot=False, save_plot=None):
    report = analyze_raw_kg(cfg, verify_checksums=verify_checksums, include_raw=include_raw)

    if output:
        out_path = resolve_path(output)
        save_json(out_path, report)
        print(f"Saved: {out_path}")
    elif not plot and not save_plot:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        if verify_checksums:
            src = report.get("source", {})
            print(f"SHA-256 ({src.get('path')}): {src.get('sha256')} | matches_manifest={src.get('matches_manifest')}")
        if include_raw or "raw_primekg" in report:
            _print_comparison_summary(report)

    if plot or save_plot:
        from data.plot_data import show_or_save_kg_balance, show_or_save_raw_vs_filtered

        if save_plot == DEFAULT_SAVE_SENTINEL:
            resolved_plot_path = resolve_path(cfg["paths"]["plots_dir"]) / "primekg_subgraph_balance.png"
            comparison_plot_path = resolve_path(cfg["paths"]["plots_dir"]) / "primekg_raw_vs_filtered.png"
        elif save_plot is not None:
            resolved_plot_path = resolve_path(save_plot)
            comparison_plot_path = resolved_plot_path.with_name(
                f"{resolved_plot_path.stem}_raw_vs_filtered{resolved_plot_path.suffix}"
            )
        else:
            resolved_plot_path = None
            comparison_plot_path = None

        show_or_save_kg_balance(cfg, report, save_path=resolved_plot_path)
        if "raw_primekg" in report:
            show_or_save_raw_vs_filtered(report, save_path=comparison_plot_path)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--verify-checksums", action="store_true", help="Verify SHA-256 of data/raw/kg.csv against source.json")
    parser.add_argument(
        "--include-raw",
        "--compare-raw",
        dest="include_raw",
        action="store_true",
        help="Scan raw kg.csv and include full Raw vs Filtered PrimeKG comparison",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--plot", action="store_true", help="Display PrimeKG distribution charts")
    parser.add_argument(
        "--save-plot",
        nargs="?",
        const=DEFAULT_SAVE_SENTINEL,
        help="Save plot PNG(s) (defaults to metric/plots/ if path omitted)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_analyze(
        cfg,
        verify_checksums=args.verify_checksums,
        include_raw=args.include_raw,
        output=args.output,
        plot=args.plot,
        save_plot=args.save_plot,
    )


if __name__ == "__main__":
    main()
