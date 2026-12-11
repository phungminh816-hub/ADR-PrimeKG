"""Phase 3: Leak-free Train/Val/Test splitting of drug_effect edges + fixed negatives."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import HeteroData

from train.utils import load_config, load_json, resolve_path, save_json, sha256_file


def _encode_pairs(u_arr, v_arr, stride):
    return u_arr.astype(np.int64) * int(stride) + v_arr.astype(np.int64)


def _sample_fixed_negatives(pos_edge_index, num_phenotypes, all_pos_keys_sorted, ratio, rng):
    """Sample unique negative (drug, phenotype) pairs guaranteed disjoint from all_pos_keys_sorted."""
    pos_drugs = pos_edge_index[0].numpy().astype(np.int64)
    total_needed = len(pos_drugs) * int(ratio)

    unique_drugs, drug_counts = np.unique(pos_drugs, return_counts=True)
    chosen_d_parts = []
    chosen_p_parts = []
    spare_d_parts = []
    spare_p_parts = []

    for d, cnt in zip(unique_drugs, drug_counts):
        d_int = int(d)
        start_key = d_int * int(num_phenotypes)
        end_key = (d_int + 1) * int(num_phenotypes)
        lo = int(np.searchsorted(all_pos_keys_sorted, start_key, side="left"))
        hi = int(np.searchsorted(all_pos_keys_sorted, end_key, side="left"))
        known_p = all_pos_keys_sorted[lo:hi] - start_key

        avail_mask = np.ones(num_phenotypes, dtype=bool)
        if len(known_p) > 0:
            avail_mask[known_p] = False
        avail_p = np.flatnonzero(avail_mask)

        desired = int(cnt) * int(ratio)
        take = min(desired, len(avail_p))
        if len(avail_p) > 0:
            perm = rng.permutation(len(avail_p))
            picked = avail_p[perm[:take]]
            leftover = avail_p[perm[take:]]
        else:
            picked = np.empty(0, dtype=np.int64)
            leftover = np.empty(0, dtype=np.int64)

        if take > 0:
            chosen_d_parts.append(np.full(take, d_int, dtype=np.int64))
            chosen_p_parts.append(picked)
        if len(leftover) > 0:
            spare_d_parts.append(np.full(len(leftover), d_int, dtype=np.int64))
            spare_p_parts.append(leftover)

    total_taken = sum(len(x) for x in chosen_d_parts)
    deficit = total_needed - total_taken
    if deficit > 0:
        total_spare = sum(len(x) for x in spare_d_parts)
        if total_spare < deficit:
            raise ValueError(
                f"Cannot sample {total_needed} unique negatives: only {total_taken + total_spare} non-positive pairs exist."
            )
        all_spare_d = np.concatenate(spare_d_parts)
        all_spare_p = np.concatenate(spare_p_parts)
        extra_idx = rng.choice(total_spare, size=deficit, replace=False)
        chosen_d_parts.append(all_spare_d[extra_idx])
        chosen_p_parts.append(all_spare_p[extra_idx])

    neg_drugs = np.concatenate(chosen_d_parts) if chosen_d_parts else np.empty(0, dtype=np.int64)
    chosen_phenos = np.concatenate(chosen_p_parts) if chosen_p_parts else np.empty(0, dtype=np.int64)

    # Final strict assertions: exact count, 100% unique pairs, and zero overlap with all positives
    assert len(neg_drugs) == total_needed and len(chosen_phenos) == total_needed
    final_keys = _encode_pairs(neg_drugs, chosen_phenos, num_phenotypes)
    assert len(np.unique(final_keys)) == total_needed
    idx = np.searchsorted(all_pos_keys_sorted, final_keys)
    assert not np.any(
        (idx < len(all_pos_keys_sorted))
        & (all_pos_keys_sorted[np.minimum(idx, len(all_pos_keys_sorted) - 1)] == final_keys)
    )

    neg_arr = np.vstack([neg_drugs, chosen_phenos])
    return torch.from_numpy(np.ascontiguousarray(neg_arr)).long()


def split_edges(cfg, mode_override=None, seed_override=None):
    seed = int(seed_override if seed_override is not None else cfg["seed"])
    mode = mode_override or cfg["split"]["mode"]
    if mode not in ("random_edge", "drug_split"):
        raise ValueError(f"Unsupported split mode: {mode}")

    graph_pt = resolve_path(cfg["paths"]["graph_pt"])
    stats_path = resolve_path(cfg["paths"]["graph_stats_json"])
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    if not graph_pt.is_file():
        raise FileNotFoundError(f"Processed graph not found: {graph_pt}. Run 'python main.py build-graph' first.")
    if stats_path.is_file():
        expected_sha = load_json(stats_path).get("graph_pt_sha256")
        if expected_sha and sha256_file(graph_pt) != expected_sha:
            raise ValueError("primekg_adr.pt checksum mismatch against graph_stats.json.")

    data = torch.load(graph_pt, map_location="cpu", weights_only=False)
    target_et = tuple(cfg["graph"]["target_relation"])
    target_ei = data[target_et].edge_index
    num_edges = int(target_ei.size(1))
    num_drugs = int(data["drug"].num_nodes)
    num_phenotypes = int(data["effect/phenotype"].num_nodes)

    train_ratio = float(cfg["split"]["train_ratio"])
    val_ratio = float(cfg["split"]["val_ratio"])
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("Invalid split ratios.")

    rng = np.random.default_rng(seed)

    if mode == "random_edge":
        perm = rng.permutation(num_edges)
        n_train = int(num_edges * train_ratio)
        n_val = int(num_edges * val_ratio)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]
        drug_overlap_check = None
    else:
        src_drugs = target_ei[0].numpy()
        unique_drugs = np.unique(src_drugs)
        perm_drugs = rng.permutation(unique_drugs)
        nd_train = int(len(perm_drugs) * train_ratio)
        nd_val = int(len(perm_drugs) * val_ratio)
        tr_drugs = set(perm_drugs[:nd_train].tolist())
        va_drugs = set(perm_drugs[nd_train:nd_train + nd_val].tolist())
        te_drugs = set(perm_drugs[nd_train + nd_val:].tolist())

        assert len(tr_drugs & va_drugs) == 0 and len(tr_drugs & te_drugs) == 0 and len(va_drugs & te_drugs) == 0
        train_idx = np.flatnonzero(np.isin(src_drugs, list(tr_drugs)))
        val_idx = np.flatnonzero(np.isin(src_drugs, list(va_drugs)))
        test_idx = np.flatnonzero(np.isin(src_drugs, list(te_drugs)))
        drug_overlap_check = {"train_val": 0, "train_test": 0, "val_test": 0}

    train_pos = target_ei[:, torch.from_numpy(train_idx).long()].contiguous()
    val_pos = target_ei[:, torch.from_numpy(val_idx).long()].contiguous()
    test_pos = target_ei[:, torch.from_numpy(test_idx).long()].contiguous()

    # Build leak-free train_graph (ONLY train_pos for drug_effect + rev_drug_effect)
    train_graph = HeteroData()
    for nt in data.node_types:
        train_graph[nt].num_nodes = int(data[nt].num_nodes)

    train_graph[target_et].edge_index = train_pos
    train_graph["effect/phenotype", "rev_drug_effect", "drug"].edge_index = train_pos.flip(0).contiguous()

    for et in data.edge_types:
        if et == target_et:
            continue
        src_t, rel, dst_t = et
        ei = data[et].edge_index
        if src_t == dst_t:
            # Undirected symmetrized without self-loops or duplicates
            both = torch.cat([ei, ei.flip(0)], dim=1)
            both = torch.unique(both, dim=1)
            train_graph[et].edge_index = both.contiguous()
        else:
            train_graph[et].edge_index = ei.contiguous()
            train_graph[dst_t, f"rev_{rel}", src_t].edge_index = ei.flip(0).contiguous()

    # Explicit Data Leakage Assertion: ZERO Val/Test drug_effect edges inside train_graph
    tr_keys = set(_encode_pairs(train_pos[0].numpy(), train_pos[1].numpy(), num_phenotypes).tolist())
    va_keys = set(_encode_pairs(val_pos[0].numpy(), val_pos[1].numpy(), num_phenotypes).tolist())
    te_keys = set(_encode_pairs(test_pos[0].numpy(), test_pos[1].numpy(), num_phenotypes).tolist())
    assert len(tr_keys & va_keys) == 0 and len(tr_keys & te_keys) == 0 and len(va_keys & te_keys) == 0

    rev_ei = train_graph["effect/phenotype", "rev_drug_effect", "drug"].edge_index
    rev_keys = set(_encode_pairs(rev_ei[1].numpy(), rev_ei[0].numpy(), num_phenotypes).tolist())
    assert len(rev_keys & va_keys) == 0 and len(rev_keys & te_keys) == 0

    # Sample fixed negatives for Val & Test at configured ratios (default 1:1 and 1:5)
    all_pos_keys_sorted = np.sort(_encode_pairs(target_ei[0].numpy(), target_ei[1].numpy(), num_phenotypes))
    eval_ratios = [int(r) for r in cfg["split"]["eval_neg_ratios"]]

    splits_payload = {
        "train_pos": train_pos,
        "val_pos": val_pos,
        "test_pos": test_pos,
        "val_neg": {},
        "test_neg": {},
        "all_pos_edge_index": target_ei,
    }
    neg_counts = {"val": {}, "test": {}}
    for r in eval_ratios:
        v_neg = _sample_fixed_negatives(val_pos, num_phenotypes, all_pos_keys_sorted, r, rng)
        t_neg = _sample_fixed_negatives(test_pos, num_phenotypes, all_pos_keys_sorted, r, rng)
        splits_payload["val_neg"][r] = v_neg
        splits_payload["test_neg"][r] = t_neg
        neg_counts["val"][f"1:{r}"] = int(v_neg.size(1))
        neg_counts["test"][f"1:{r}"] = int(t_neg.size(1))

    train_graph_pt = splits_dir / "train_graph.pt"
    splits_pt = splits_dir / "splits.pt"
    split_meta_json = splits_dir / "split_meta.json"

    torch.save(train_graph, train_graph_pt)
    torch.save(splits_payload, splits_pt)

    split_meta = {
        "mode": mode,
        "seed": seed,
        "ratios": [train_ratio, val_ratio, round(1.0 - train_ratio - val_ratio, 6)],
        "num_drugs": num_drugs,
        "num_phenotypes": num_phenotypes,
        "positive_edge_counts": {
            "total": num_edges,
            "train": int(train_pos.size(1)),
            "val": int(val_pos.size(1)),
            "test": int(test_pos.size(1)),
        },
        "negative_edge_counts": neg_counts,
        "drug_counts_with_adr": {
            "train": int(train_pos[0].unique().numel()),
            "val": int(val_pos[0].unique().numel()),
            "test": int(test_pos[0].unique().numel()),
        },
        "drug_overlap": drug_overlap_check,
        "leakage_verified_zero_val_test_in_train_graph": True,
        "files": {
            "train_graph.pt": sha256_file(train_graph_pt),
            "splits.pt": sha256_file(splits_pt),
        },
    }
    save_json(split_meta_json, split_meta)

    print(f"\n=== Leak-Free Split Complete (mode={mode}, seed={seed}) ===")
    print(f"Train pos: {train_pos.size(1):,} | Val pos: {val_pos.size(1):,} | Test pos: {test_pos.size(1):,}")
    for r in eval_ratios:
        print(f"Fixed negatives 1:{r} -> Val={neg_counts['val'][f'1:{r}']:,}, Test={neg_counts['test'][f'1:{r}']:,}")
    print(f"Train graph edge types ({len(train_graph.edge_types)}): {train_graph.edge_types}")
    print(f"Saved: {train_graph_pt}, {splits_pt}, {split_meta_json}")
    return train_graph, splits_payload, split_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--mode", choices=["random_edge", "drug_split"], help="Override split.mode from config")
    parser.add_argument("--seed", type=int, help="Override seed from config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    split_edges(cfg, mode_override=args.mode, seed_override=args.seed)


if __name__ == "__main__":
    main()
