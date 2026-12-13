"""Phase 6.1: Full Test evaluation (optimal F1 threshold from Val, ROC-AUC, PR-AUC, Hits@K, MRR)."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from train.model import HeteroADRModel
from train.utils import (
    ROOT,
    load_config,
    load_json,
    resolve_device,
    resolve_path,
    resolve_run_dir,
    save_json,
    sha256_file,
)


def _find_optimal_threshold(y_true, y_score):
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, float(f1_score(y_true, y_score >= 0.5, zero_division=0))
    p = prec[:-1]
    r = rec[:-1]
    denom = p + r
    f1s = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0.0)
    best_idx = int(np.argmax(f1s))
    return round(float(thresholds[best_idx]), 6), float(f1s[best_idx])


@torch.inference_mode()
def compute_filtered_ranking(model, z_dict, test_pos, all_pos_edge_index, ks=(10, 50), chunk_size=256):
    """Compute filtered Hits@K and MRR over all Test positive edges."""
    known_by_drug = defaultdict(set)
    all_u = all_pos_edge_index[0].cpu().numpy()
    all_v = all_pos_edge_index[1].cpu().numpy()
    for u, v in zip(all_u, all_v):
        known_by_drug[int(u)].add(int(v))

    test_by_drug = defaultdict(list)
    test_u = test_pos[0].cpu().numpy()
    test_v = test_pos[1].cpu().numpy()
    for u, v in zip(test_u, test_v):
        test_by_drug[int(u)].append(int(v))

    unique_drugs = sorted(test_by_drug.keys())
    ranks = []
    device = z_dict["drug"].device

    for start in tqdm(range(0, len(unique_drugs), chunk_size), desc="Filtered Link Ranking", unit="batch"):
        batch_drugs = unique_drugs[start:start + chunk_size]
        drug_tensor = torch.tensor(batch_drugs, dtype=torch.long, device=device)
        batch_scores = model.score_all_phenotypes(z_dict, drug_tensor).float()  # [B, P]

        for local_idx, d_idx in enumerate(batch_drugs):
            row_scores = batch_scores[local_idx]
            known_set = known_by_drug[d_idx]
            for pos_p in test_by_drug[d_idx]:
                target_score = row_scores[pos_p]
                masked_scores = row_scores.clone()
                if len(known_set) > 1:
                    other_pos = [p for p in known_set if p != pos_p]
                    masked_scores[other_pos] = float("-inf")
                strictly_higher = int((masked_scores > target_score).sum().item())
                # Subtract 1 for target itself so tie count counts only other items with equal score
                equal_others = max(0, int((masked_scores == target_score).sum().item()) - 1)
                rank = 1.0 + strictly_higher + 0.5 * equal_others
                ranks.append(rank)

    ranks_arr = np.asarray(ranks, dtype=np.float64)
    results = {"num_test_queries": int(len(ranks_arr)), "mrr": float(np.mean(1.0 / ranks_arr))}
    for k in ks:
        results[f"hits@{int(k)}"] = float(np.mean(ranks_arr <= float(k)))
    return results


def _resolve_target_run(run_dir, ckpt, runs_dir):
    if run_dir is not None:
        return resolve_run_dir(run_dir, runs_dir)
    ckpt_run = ckpt.get("run_dir")
    if ckpt_run:
        p = Path(ckpt_run)
        if p.exists():
            return p
        migrated = resolve_path(runs_dir) / p.name
        if migrated.exists():
            return migrated
    return None


@torch.inference_mode()
def evaluate_model(cfg, checkpoint_path=None, run_dir=None, device_override=None):
    runs_dir = cfg["paths"].get("runs_dir", cfg["paths"]["metric_dir"])
    resolved_run = resolve_run_dir(run_dir, runs_dir) if run_dir is not None else None
    if resolved_run is not None and checkpoint_path is None:
        checkpoint_path = resolved_run / "best_model.pt"

    ckpt_path = resolve_path(checkpoint_path or cfg["paths"]["best_model_pt"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run 'python main.py train' first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    train_graph_pt = splits_dir / "train_graph.pt"
    splits_pt = splits_dir / "splits.pt"
    split_meta_json = splits_dir / "split_meta.json"

    split_meta = load_json(split_meta_json)
    for fname, p in (("train_graph.pt", train_graph_pt), ("splits.pt", splits_pt)):
        expected = split_meta["files"].get(fname)
        if expected and sha256_file(p) != expected:
            raise ValueError(f"Checksum mismatch for {p}.")

    train_graph = torch.load(train_graph_pt, map_location="cpu", weights_only=False)
    splits = torch.load(splits_pt, map_location="cpu", weights_only=False)

    device = resolve_device(device_override or cfg["train"]["device"])
    use_amp = bool(cfg["train"]["use_amp"]) and device.type == "cuda"
    decode_chunk_size = int(cfg["train"].get("decode_chunk_size", 65536))

    model = HeteroADRModel(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    edge_index_dict = {tuple(et): train_graph[et].edge_index.to(device) for et in train_graph.edge_types}
    with torch.amp.autocast("cuda", enabled=use_amp):
        z_dict = model.encode(edge_index_dict)

    val_pos = splits["val_pos"].to(device)
    test_pos = splits["test_pos"].to(device)

    with torch.amp.autocast("cuda", enabled=use_amp):
        val_pos_probs = torch.sigmoid(model.decode(z_dict, val_pos, chunk_size=decode_chunk_size).float()).cpu().numpy()
        test_pos_probs = torch.sigmoid(model.decode(z_dict, test_pos, chunk_size=decode_chunk_size).float()).cpu().numpy()

    pair_metrics = {}
    npz_payload = {}

    for ratio in sorted(int(r) for r in splits["val_neg"].keys()):
        val_neg = splits["val_neg"][ratio].to(device)
        test_neg = splits["test_neg"][ratio].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            val_neg_probs = torch.sigmoid(model.decode(z_dict, val_neg, chunk_size=decode_chunk_size).float()).cpu().numpy()
            test_neg_probs = torch.sigmoid(model.decode(z_dict, test_neg, chunk_size=decode_chunk_size).float()).cpu().numpy()

        val_y = np.concatenate([np.ones(len(val_pos_probs), dtype=np.int32), np.zeros(len(val_neg_probs), dtype=np.int32)])
        val_s = np.concatenate([val_pos_probs, val_neg_probs])
        tau_star, val_f1_star = _find_optimal_threshold(val_y, val_s)

        test_y = np.concatenate([np.ones(len(test_pos_probs), dtype=np.int32), np.zeros(len(test_neg_probs), dtype=np.int32)])
        test_s = np.concatenate([test_pos_probs, test_neg_probs])
        test_pred = test_s >= tau_star

        key = f"1:{ratio}"
        pair_metrics[key] = {
            "optimal_threshold_from_val": tau_star,
            "val_f1_at_tau": val_f1_star,
            "val_roc_auc": float(roc_auc_score(val_y, val_s)),
            "val_pr_auc": float(average_precision_score(val_y, val_s)),
            "test_roc_auc": float(roc_auc_score(test_y, test_s)),
            "test_pr_auc": float(average_precision_score(test_y, test_s)),
            "test_f1": float(f1_score(test_y, test_pred, zero_division=0)),
            "test_precision": float(precision_score(test_y, test_pred, zero_division=0)),
            "test_recall": float(recall_score(test_y, test_pred, zero_division=0)),
            "test_pos_count": int(len(test_pos_probs)),
            "test_neg_count": int(len(test_neg_probs)),
        }
        npz_payload[f"y_1to{ratio}"] = test_y
        npz_payload[f"s_1to{ratio}"] = test_s

    ranking_ks = [int(k) for k in cfg["eval"].get("ranking_ks", [10, 50])]
    ranking_chunk = int(cfg["eval"].get("ranking_chunk_size", 256))
    ranking_metrics = compute_filtered_ranking(
        model,
        z_dict,
        splits["test_pos"],
        splits["all_pos_edge_index"],
        ks=ranking_ks,
        chunk_size=ranking_chunk,
    )

    try:
        ckpt_display = ckpt_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        ckpt_display = ckpt_path.as_posix()

    report = {
        "checkpoint": ckpt_display,
        "best_epoch": int(ckpt.get("best_epoch", 0)),
        "split_mode": split_meta["mode"],
        "seed": split_meta["seed"],
        "encoder_type": ckpt["model_kwargs"]["encoder_type"],
        "hidden_dim": ckpt["model_kwargs"]["hidden_dim"],
        "loss_type": ckpt.get("config", {}).get("loss", {}).get("type", cfg["loss"]["type"]),
        "sampler_mode": ckpt.get("config", {}).get("sampler", {}).get("mode", cfg["sampler"]["mode"]),
        "pair_metrics": pair_metrics,
        "ranking_metrics": ranking_metrics,
    }

    test_metrics_json = resolve_path(cfg["paths"]["test_metrics_json"])
    test_preds_npz = resolve_path(
        cfg["paths"].get("test_predictions_npz", Path(cfg["paths"]["latest_dir"]) / "test_predictions.npz")
    )
    test_metrics_json.parent.mkdir(parents=True, exist_ok=True)
    test_preds_npz.parent.mkdir(parents=True, exist_ok=True)
    save_json(test_metrics_json, report)
    np.savez_compressed(test_preds_npz, **npz_payload)

    # Mirror into metric/runs/<run_id> folder if available
    target_run = _resolve_target_run(resolved_run, ckpt, runs_dir)
    if target_run is not None:
        save_json(target_run / "test_metrics.json", report)
        np.savez_compressed(target_run / "test_predictions.npz", **npz_payload)

    print("\n=== Test Evaluation Summary ===")
    print(f"Checkpoint: {ckpt_path} (best_epoch={report['best_epoch']}, split={report['split_mode']})")
    for key, m in pair_metrics.items():
        print(
            f"  [{key}] tau*={m['optimal_threshold_from_val']:.4f} | "
            f"Test ROC-AUC={m['test_roc_auc']:.4f} | PR-AUC={m['test_pr_auc']:.4f} | "
            f"F1={m['test_f1']:.4f} (P={m['test_precision']:.4f}, R={m['test_recall']:.4f})"
        )
    ks_str = " | ".join(f"Hits@{k}={ranking_metrics[f'hits@{k}']:.4f}" for k in ranking_ks)
    print(f"  [Filtered Ranking over {ranking_metrics['num_test_queries']:,} queries] MRR={ranking_metrics['mrr']:.4f} | {ks_str}")
    print(f"Saved: {test_metrics_json}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Path to best_model.pt")
    parser.add_argument("--run", type=Path, help="Optional metric/runs/<run_id> directory or run name")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override device")
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate_model(cfg, checkpoint_path=args.checkpoint, run_dir=args.run, device_override=args.device)


if __name__ == "__main__":
    main()
