"""Phase 2.2: Filter PrimeKG subgraph, map IDs, and package PyG HeteroData."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from tqdm import tqdm

from train.utils import load_config, load_json, resolve_path, save_json, sha256_file

CANONICAL_SCHEMA = {
    "drug_effect": ("drug", "effect/phenotype"),
    "drug_protein": ("drug", "gene/protein"),
    "indication": ("drug", "disease"),
    "contraindication": ("drug", "disease"),
    "off-label use": ("drug", "disease"),
    "protein_protein": ("gene/protein", "gene/protein"),
    "pathway_protein": ("pathway", "gene/protein"),
}


def build_hetero_graph(cfg):
    raw_csv = resolve_path(cfg["paths"]["raw_kg_csv"])
    manifest_path = resolve_path(cfg["paths"]["raw_manifest"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    graph_pt = resolve_path(cfg["paths"]["graph_pt"])
    id_maps_json = resolve_path(cfg["paths"]["id_maps_json"])
    graph_stats_json = resolve_path(cfg["paths"]["graph_stats_json"])

    if not raw_csv.is_file():
        raise FileNotFoundError(f"Raw PrimeKG CSV not found: {raw_csv}. Run 'python main.py download' first.")

    raw_sha = sha256_file(raw_csv)
    if manifest_path.is_file():
        expected = load_json(manifest_path).get("sha256")
        if expected and raw_sha != expected:
            raise ValueError(f"Raw PrimeKG SHA-256 mismatch against {manifest_path}.")

    allowed_types = set(cfg["graph"]["allowed_node_types"])
    allowed_relations = set(cfg["graph"]["allowed_relations"])
    missing_schema = allowed_relations - set(CANONICAL_SCHEMA)
    if missing_schema:
        raise ValueError(f"Unsupported relations without canonical schema: {sorted(missing_schema)}")

    node_names = {nt: {} for nt in allowed_types}
    edge_sets = {rel: set() for rel in allowed_relations}
    raw_rows_total = 0
    kept_rows = 0
    self_loops_removed = 0

    usecols = ["relation", "x_id", "x_type", "x_name", "y_id", "y_type", "y_name"]
    chunks = pd.read_csv(raw_csv, usecols=usecols, dtype=str, chunksize=500_000, keep_default_na=False)
    for chunk in tqdm(chunks, desc="Reading PrimeKG chunks", unit="chunk"):
        raw_rows_total += len(chunk)
        mask = (
            chunk["relation"].isin(allowed_relations)
            & chunk["x_type"].isin(allowed_types)
            & chunk["y_type"].isin(allowed_types)
        )
        sub = chunk.loc[mask]
        if sub.empty:
            continue

        rels = sub["relation"].to_numpy()
        x_ids = sub["x_id"].to_numpy()
        x_types = sub["x_type"].to_numpy()
        x_names = sub["x_name"].to_numpy()
        y_ids = sub["y_id"].to_numpy()
        y_types = sub["y_type"].to_numpy()
        y_names = sub["y_name"].to_numpy()

        for rel, xi, xt, xn, yi, yt, yn in zip(rels, x_ids, x_types, x_names, y_ids, y_types, y_names):
            if not xi or not yi:
                continue
            src_type, dst_type = CANONICAL_SCHEMA[rel]
            if xt == src_type and yt == dst_type:
                s_id, s_name, d_id, d_name = xi, xn, yi, yn
            elif yt == src_type and xt == dst_type:
                s_id, s_name, d_id, d_name = yi, yn, xi, xn
            else:
                continue

            if src_type == dst_type:
                if s_id == d_id:
                    self_loops_removed += 1
                    continue
                if s_id > d_id:
                    s_id, s_name, d_id, d_name = d_id, d_name, s_id, s_name

            edge_sets[rel].add((s_id, d_id))
            kept_rows += 1
            if s_id not in node_names[src_type] and s_name:
                node_names[src_type][s_id] = s_name
            if d_id not in node_names[dst_type] and d_name:
                node_names[dst_type][d_id] = d_name

    # Collect strictly non-isolated nodes per node_type
    active_ids = {nt: set() for nt in allowed_types}
    for rel, pairs in edge_sets.items():
        src_type, dst_type = CANONICAL_SCHEMA[rel]
        for s_id, d_id in pairs:
            active_ids[src_type].add(s_id)
            active_ids[dst_type].add(d_id)

    id_maps = {}
    for nt in cfg["graph"]["allowed_node_types"]:
        sorted_ids = sorted(active_ids[nt])
        id2idx = {orig_id: idx for idx, orig_id in enumerate(sorted_ids)}
        idx2name = [node_names[nt].get(orig_id) or orig_id for orig_id in sorted_ids]
        id_maps[nt] = {
            "id2idx": id2idx,
            "idx2id": sorted_ids,
            "idx2name": idx2name,
        }

    data = HeteroData()
    node_counts = {}
    for nt in cfg["graph"]["allowed_node_types"]:
        count = len(id_maps[nt]["idx2id"])
        data[nt].num_nodes = count
        node_counts[nt] = count

    edge_counts = {}
    for rel in cfg["graph"]["allowed_relations"]:
        src_type, dst_type = CANONICAL_SCHEMA[rel]
        s_map = id_maps[src_type]["id2idx"]
        d_map = id_maps[dst_type]["id2idx"]
        pairs = sorted((s_map[s_id], d_map[d_id]) for s_id, d_id in edge_sets[rel])
        if pairs:
            arr = np.asarray(pairs, dtype=np.int64).T
            edge_index = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        data[src_type, rel, dst_type].edge_index = edge_index
        edge_counts[f"({src_type}, {rel}, {dst_type})"] = int(edge_index.size(1))

    processed_dir.mkdir(parents=True, exist_ok=True)
    save_json(id_maps_json, id_maps)
    torch.save(data, graph_pt)
    graph_sha = sha256_file(graph_pt)

    # Degree stats for target drug_effect edges
    target_ei = data["drug", "drug_effect", "effect/phenotype"].edge_index
    num_drugs_with_adr = int(target_ei[0].unique().numel()) if target_ei.numel() else 0
    num_pheno_with_adr = int(target_ei[1].unique().numel()) if target_ei.numel() else 0
    density = (
        float(target_ei.size(1)) / (node_counts["drug"] * node_counts["effect/phenotype"])
        if node_counts["drug"] and node_counts["effect/phenotype"]
        else 0.0
    )

    stats = {
        "raw_kg_sha256": raw_sha,
        "graph_pt_sha256": graph_sha,
        "raw_rows_scanned": raw_rows_total,
        "matched_rows_before_dedup": kept_rows,
        "self_loops_removed": self_loops_removed,
        "total_nodes": sum(node_counts.values()),
        "total_edges": sum(edge_counts.values()),
        "node_counts": node_counts,
        "edge_counts": edge_counts,
        "target_relation_stats": {
            "edges": int(target_ei.size(1)),
            "drugs_with_adr": num_drugs_with_adr,
            "phenotypes_with_adr": num_pheno_with_adr,
            "matrix_density": density,
        },
    }
    save_json(graph_stats_json, stats)

    print("\n=== PrimeKG ADR Subgraph Summary ===")
    print(f"Scanned raw rows : {raw_rows_total:,}")
    print(f"Total nodes      : {stats['total_nodes']:,}")
    for nt, cnt in node_counts.items():
        print(f"  - {nt:<18}: {cnt:,}")
    print(f"Total unique edges: {stats['total_edges']:,} (self-loops removed: {self_loops_removed:,})")
    for et, cnt in edge_counts.items():
        print(f"  - {et:<46}: {cnt:,}")
    print(
        f"Target drug_effect density: {density:.5f} "
        f"({num_drugs_with_adr:,} drugs x {num_pheno_with_adr:,} phenotypes)"
    )
    print(f"Saved graph  : {graph_pt}")
    print(f"Saved id_maps: {id_maps_json}")
    print(f"Saved stats  : {graph_stats_json}")
    return data, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_hetero_graph(cfg)


if __name__ == "__main__":
    main()
