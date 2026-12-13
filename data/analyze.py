"""Inspect PrimeKG raw kg.csv, processed subgraph statistics, raw-vs-filtered comparison, and plots."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from train.utils import ROOT, load_config, load_json, resolve_path, save_json, sha256_file


def _pct(part, whole):
    return round((100.0 * part / whole), 2) if whole else 0.0


def scan_raw_primekg(raw_csv, allowed_types, allowed_rels, chunksize=500_000):
    """Stream raw kg.csv to compute exact node, relation, and data-quality counts."""
    raw_node_sets = defaultdict(set)
    all_rel_counts = Counter()
    filtered_rel_counts = Counter()
    raw_rows_total = 0
    raw_missing_id_rows = 0
    raw_self_loop_rows = 0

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

        missing_mask = (chunk["x_id"] == "") | (chunk["y_id"] == "")
        raw_missing_id_rows += int(missing_mask.sum())
        self_loop_mask = (~missing_mask) & (chunk["x_type"] == chunk["y_type"]) & (chunk["x_id"] == chunk["y_id"])
        raw_self_loop_rows += int(self_loop_mask.sum())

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
        "raw_missing_id_rows": int(raw_missing_id_rows),
        "raw_self_loop_rows": int(raw_self_loop_rows),
        "raw_num_node_types": len(raw_node_counts),
        "raw_total_nodes": int(sum(raw_node_counts.values())),
        "raw_node_counts": raw_node_counts,
        "raw_num_relations": len(raw_relation_counts),
        "raw_relation_counts": raw_relation_counts,
        "filtered_relation_row_counts": filtered_relation_row_counts,
        "filtered_matched_rows_total": int(sum(filtered_relation_row_counts.values())),
    }


def _load_or_scan_raw_primekg(raw_csv, raw_stats_path, allowed_types, allowed_rels, rescan=False):
    raw_bytes = raw_csv.stat().st_size
    sorted_types = sorted(allowed_types)
    sorted_rels = sorted(allowed_rels)

    if not rescan and raw_stats_path.is_file():
        cached = load_json(raw_stats_path)
        if (
            cached.get("raw_kg_bytes") == raw_bytes
            and cached.get("allowed_node_types") == sorted_types
            and cached.get("allowed_relations") == sorted_rels
            and "raw_missing_id_rows" in cached
            and "raw_self_loop_rows" in cached
        ):
            return {k: v for k, v in cached.items() if k not in ("raw_kg_bytes", "allowed_node_types", "allowed_relations")}

    scanned = scan_raw_primekg(raw_csv, allowed_types, allowed_rels)
    cache_payload = {
        "raw_kg_bytes": raw_bytes,
        "allowed_node_types": sorted_types,
        "allowed_relations": sorted_rels,
        **scanned,
    }
    save_json(raw_stats_path, cache_payload)
    return scanned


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
            "raw_missing_id_rows": raw_summary["raw_missing_id_rows"],
            "raw_self_loop_rows": raw_summary["raw_self_loop_rows"],
            "schema_matched_rows": matched_rows,
            "filtered_unique_edges": proc_total_edges,
            "matched_row_pct_of_raw": _pct(matched_rows, raw_rows),
            "edge_retention_pct_of_raw_rows": _pct(proc_total_edges, raw_rows),
            "dedup_ratio_pct_of_matched": _pct(proc_total_edges, matched_rows),
        },
        "per_node_type": per_node_type,
        "per_relation": per_relation,
    }


def analyze_raw_kg(cfg, verify_checksums=False, skip_raw=False, rescan_raw=False):
    raw_csv = resolve_path(cfg["paths"]["raw_kg_csv"])
    manifest_path = resolve_path(cfg["paths"]["raw_manifest"])
    raw_stats_path = resolve_path(cfg["paths"].get("raw_stats_json", Path(cfg["paths"]["raw_dir"]) / "raw_stats.json"))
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

    if not skip_raw or not has_processed:
        allowed_types = set(cfg["graph"]["allowed_node_types"])
        allowed_rels = set(cfg["graph"]["allowed_relations"])
        report["raw_primekg"] = _load_or_scan_raw_primekg(
            raw_csv, raw_stats_path, allowed_types, allowed_rels, rescan=rescan_raw
        )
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
        print(
            f"Raw quality: missing_id_rows={s['raw_missing_id_rows']:,} | "
            f"self_loop_rows={s['raw_self_loop_rows']:,}"
        )
    elif "raw_primekg" in report:
        r = report["raw_primekg"]
        print("\n=== Raw PrimeKG Scan Summary ===")
        print(f"Raw rows   : {r['raw_rows_total']:,}")
        print(f"Node types : {r['raw_num_node_types']} ({r['raw_total_nodes']:,} unique nodes)")
        print(f"Relations  : {r['raw_num_relations']} ({r['filtered_matched_rows_total']:,} rows match target schema)")
        print(
            f"Raw quality: missing_id_rows={r['raw_missing_id_rows']:,} | "
            f"self_loop_rows={r['raw_self_loop_rows']:,}"
        )


def run_analyze(cfg, verify_checksums=False, skip_raw=False, rescan_raw=False, output=None, plot=False):
    report = analyze_raw_kg(cfg, verify_checksums=verify_checksums, skip_raw=skip_raw, rescan_raw=rescan_raw)

    if output:
        out_path = resolve_path(output)
        save_json(out_path, report)
        print(f"Saved: {out_path}")
    elif not plot:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        if verify_checksums:
            src = report.get("source", {})
            print(f"SHA-256 ({src.get('path')}): {src.get('sha256')} | matches_manifest={src.get('matches_manifest')}")
        if "raw_primekg" in report:
            _print_comparison_summary(report)

    if plot:
        from data.plot_data import plot_kg_balance, plot_raw_vs_filtered

        if "raw_primekg" in report:
            plot_raw_vs_filtered(report)
        plot_kg_balance(cfg, report)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--verify-checksums", action="store_true", help="Verify SHA-256 of data/raw/kg.csv against source.json")
    parser.add_argument(
        "--skip-raw",
        action="store_true",
        help="Skip raw kg.csv analysis when processed graph_stats.json already exists",
    )
    parser.add_argument(
        "--rescan-raw",
        action="store_true",
        help="Force re-scan of raw kg.csv instead of using cached data/raw/raw_stats.json",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--plot", action="store_true", help="Display raw & filtered PrimeKG distribution charts")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_analyze(
        cfg,
        verify_checksums=args.verify_checksums,
        skip_raw=args.skip_raw,
        rescan_raw=args.rescan_raw,
        output=args.output,
        plot=args.plot,
    )


if __name__ == "__main__":
    main()
