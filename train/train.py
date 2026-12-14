import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from train.losses import build_loss
from train.model import HeteroADRModel
from train.sampler import DynamicNegativeSampler
from train.utils import (
    create_run_dir,
    finish_run,
    load_config,
    load_json,
    relative_path,
    resolve_device,
    resolve_path,
    save_json,
    set_seed,
    sha256_file,
)


@torch.inference_mode()
def evaluate_validation(model, edge_index_dict, val_pos, val_neg_dict, decode_chunk_size, use_amp):
    model.eval()
    with torch.amp.autocast("cuda", enabled=use_amp):
        z_dict = model.encode(edge_index_dict)
        pos_logits = model.decode(z_dict, val_pos, chunk_size=decode_chunk_size)

    pos_probs = torch.sigmoid(pos_logits.float()).cpu().numpy()
    metrics = {}
    for ratio, neg_ei in val_neg_dict.items():
        with torch.amp.autocast("cuda", enabled=use_amp):
            neg_logits = model.decode(z_dict, neg_ei, chunk_size=decode_chunk_size)
        neg_probs = torch.sigmoid(neg_logits.float()).cpu().numpy()
        y_true = np.concatenate([np.ones(len(pos_probs), dtype=np.int32), np.zeros(len(neg_probs), dtype=np.int32)])
        y_score = np.concatenate([pos_probs, neg_probs])
        metrics[int(ratio)] = {
            "auc": float(roc_auc_score(y_true, y_score)),
            "ap": float(average_precision_score(y_true, y_score)),
        }
    return metrics


def train_model(cfg):
    seed = int(cfg["seed"])
    set_seed(seed)

    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    train_graph_pt = splits_dir / "train_graph.pt"
    splits_pt = splits_dir / "splits.pt"
    split_meta_json = splits_dir / "split_meta.json"
    best_model_pt = resolve_path(cfg["paths"]["best_model_pt"])
    history_csv = resolve_path(cfg["paths"]["train_history_csv"])
    best_model_pt.parent.mkdir(parents=True, exist_ok=True)
    history_csv.parent.mkdir(parents=True, exist_ok=True)

    for p in (train_graph_pt, splits_pt, split_meta_json):
        if not p.is_file():
            raise FileNotFoundError(f"Missing split artifact: {p}. Run 'python main.py split' first.")

    split_meta = load_json(split_meta_json)
    for fname, p in (("train_graph.pt", train_graph_pt), ("splits.pt", splits_pt)):
        expected = split_meta["files"].get(fname)
        if expected and sha256_file(p) != expected:
            raise ValueError(f"Checksum mismatch for {p} against split_meta.json.")

    train_graph = torch.load(train_graph_pt, map_location="cpu", weights_only=False)
    splits = torch.load(splits_pt, map_location="cpu", weights_only=False)

    device = resolve_device(cfg["train"]["device"])
    use_amp = bool(cfg["train"]["use_amp"]) and device.type == "cuda"
    print(f"Training on device={device} | AMP FP16={use_amp} | split_mode={split_meta['mode']} | seed={seed}")

    node_counts = {nt: int(train_graph[nt].num_nodes) for nt in train_graph.node_types}
    edge_types = [tuple(et) for et in train_graph.edge_types]
    edge_index_dict = {et: train_graph[et].edge_index.to(device) for et in edge_types}

    train_pos = splits["train_pos"].to(device)
    val_pos = splits["val_pos"].to(device)
    val_neg_dict = {int(r): ei.to(device) for r, ei in splits["val_neg"].items()}

    model_cfg = cfg["model"]
    model_kwargs = {
        "node_counts": node_counts,
        "edge_types": edge_types,
        "hidden_dim": int(model_cfg["hidden_dim"]),
        "num_layers": int(model_cfg["num_layers"]),
        "dropout": float(model_cfg["dropout"]),
        "encoder_type": str(model_cfg["encoder_type"]),
        "gat_heads": int(model_cfg.get("gat_heads", 4)),
        "use_residual": bool(model_cfg.get("use_residual", True)),
    }
    model = HeteroADRModel(**model_kwargs).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_kwargs['encoder_type']} | hidden_dim={model_kwargs['hidden_dim']} | params={param_count:,}")

    sampler_cfg = cfg["sampler"]
    sampler = DynamicNegativeSampler(
        train_pos_edge_index=splits["train_pos"],
        num_drugs=node_counts["drug"],
        num_phenotypes=node_counts["effect/phenotype"],
        neg_ratio=int(sampler_cfg["neg_ratio"]),
        mode=str(sampler_cfg["mode"]),
        degree_power=float(sampler_cfg.get("degree_power", 0.75)),
        seed=seed,
    )

    criterion = build_loss(cfg["loss"]).to(device)
    train_cfg = cfg["train"]
    epochs = int(train_cfg["epochs"])
    patience = int(train_cfg["patience"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    decode_chunk_size = int(train_cfg.get("decode_chunk_size", 65536))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched_type = str(train_cfg.get("scheduler", "plateau")).lower()
    if sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(train_cfg.get("scheduler_factor", 0.5)),
            patience=int(train_cfg.get("scheduler_patience", 5)),
            min_lr=float(train_cfg.get("min_lr", 1e-5)),
        )
    elif sched_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=float(train_cfg.get("min_lr", 1e-5)),
        )
    else:
        raise ValueError(f"Unsupported scheduler: {sched_type}")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    es_ratio = int(train_cfg.get("val_neg_ratio_for_es", 5))
    if es_ratio not in val_neg_dict:
        es_ratio = sorted(val_neg_dict.keys())[0]

    tag = f"{model_kwargs['encoder_type']}_{split_meta['mode']}_{cfg['loss']['type']}"
    runs_dir = cfg["paths"].get("runs_dir", cfg["paths"]["metric_dir"])
    run_dir = create_run_dir(runs_dir, tag, seed, cfg)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_ap = -1.0
    best_val_auc = -1.0
    best_epoch = 0
    stale = 0
    history_rows = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()

        train_neg = sampler.sample(train_pos, device=device)
        all_edges = torch.cat([train_pos, train_neg], dim=1)
        targets = torch.cat([
            torch.ones(train_pos.size(1), dtype=torch.float32, device=device),
            torch.zeros(train_neg.size(1), dtype=torch.float32, device=device),
        ])

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            z_dict = model.encode(edge_index_dict)
            logits = model.decode(z_dict, all_edges, chunk_size=decode_chunk_size)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        val_metrics = evaluate_validation(model, edge_index_dict, val_pos, val_neg_dict, decode_chunk_size, use_amp)
        monitored_ap = val_metrics[es_ratio]["ap"]
        monitored_auc = val_metrics[es_ratio]["auc"]
        current_lr = float(optimizer.param_groups[0]["lr"])

        if sched_type == "plateau":
            scheduler.step(monitored_ap)
        else:
            scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": float(loss.detach().item()),
            "lr": current_lr,
            "val_auc_1to1": val_metrics.get(1, {}).get("auc"),
            "val_ap_1to1": val_metrics.get(1, {}).get("ap"),
            "val_auc_1to5": val_metrics.get(5, {}).get("auc"),
            "val_ap_1to5": val_metrics.get(5, {}).get("ap"),
            "epoch_time_s": round(time.time() - t0, 3),
        }
        history_rows.append(row)

        if monitored_ap > best_val_ap:
            best_val_ap = monitored_ap
            best_val_auc = monitored_auc
            best_epoch = epoch
            stale = 0
            ckpt_payload = {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_kwargs": model_kwargs,
                "config": copy.deepcopy(cfg),
                "split_meta": split_meta,
                "best_epoch": best_epoch,
                "best_val_ap": best_val_ap,
                "best_val_auc": best_val_auc,
                "es_neg_ratio": es_ratio,
                "run_dir": relative_path(run_dir),
            }
            torch.save(ckpt_payload, best_model_pt)
            torch.save(ckpt_payload, run_dir / "best_model.pt")
        else:
            stale += 1

        if epoch == 1 or epoch % 5 == 0 or stale == 0 or stale >= patience:
            fmt = lambda v: "-" if v is None else f"{v:.4f}"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | loss={row['train_loss']:.4f} | lr={current_lr:.2e} | "
                f"val_1:1(AUC={fmt(row['val_auc_1to1'])}, AP={fmt(row['val_ap_1to1'])}) | "
                f"val_1:5(AUC={fmt(row['val_auc_1to5'])}, AP={fmt(row['val_ap_1to5'])}) | "
                f"best={best_epoch} ({row['epoch_time_s']:.2f}s)"
            )

        if stale >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no improvement in val_ap_1to{es_ratio} for {patience} epochs).")
            break

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(history_csv, index=False)
    history_df.to_csv(run_dir / "train_history.csv", index=False)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "es_neg_ratio": es_ratio,
        "best_val_ap": best_val_ap,
        "best_val_auc": best_val_auc,
        "parameter_count": param_count,
        "split_mode": split_meta["mode"],
        "encoder_type": model_kwargs["encoder_type"],
        "loss_type": cfg["loss"]["type"],
        "sampler_mode": sampler_cfg["mode"],
        "device": str(device),
        "use_amp": use_amp,
        "peak_vram_mb": peak_vram_mb,
    }
    save_json(run_dir / "summary.json", summary)
    finish_run(run_dir)

    print(f"\nTraining complete! Best Epoch={best_epoch}, Val PR-AUC(1:{es_ratio})={best_val_ap:.4f}, Peak VRAM={peak_vram_mb} MB")
    print(f"Checkpoint saved: {relative_path(best_model_pt)}")
    print(f"History saved   : {relative_path(history_csv)}")
    print(f"Run snapshot    : {relative_path(run_dir)}")
    return run_dir, summary


def main():
    parser = argparse.ArgumentParser(description="Train HeteroADRModel with AMP FP16, LR scheduling, Early Stopping, and run snapshots.")
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--encoder", choices=["sage", "gatv2"], help="Override model.encoder_type")
    parser.add_argument("--loss", choices=["bce", "asl"], help="Override loss.type")
    parser.add_argument("--sampler", choices=["uniform", "degree"], help="Override sampler.mode")
    parser.add_argument("--epochs", type=int, help="Override train.epochs")
    parser.add_argument("--lr", type=float, help="Override train.lr")
    parser.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override train.device")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.encoder:
        cfg["model"]["encoder_type"] = args.encoder
    if args.loss:
        cfg["loss"]["type"] = args.loss
    if args.sampler:
        cfg["sampler"]["mode"] = args.sampler
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.no_amp:
        cfg["train"]["use_amp"] = False
    if args.device:
        cfg["train"]["device"] = args.device

    train_model(cfg)


if __name__ == "__main__":
    main()
