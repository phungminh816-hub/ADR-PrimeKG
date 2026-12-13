"""Unified CLI entrypoint for ADR_KG (PrimeKG Heterogeneous GNN for ADR Prediction)."""

import argparse
from pathlib import Path


def _add_common_config_arg(parser):
    parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.yaml (default: configs/config.yaml)",
    )


def _apply_train_overrides(cfg, args):
    if getattr(args, "encoder", None):
        cfg["model"]["encoder_type"] = args.encoder
    if getattr(args, "loss", None):
        cfg["loss"]["type"] = args.loss
    if getattr(args, "sampler", None):
        cfg["sampler"]["mode"] = args.sampler
    if getattr(args, "epochs", None) is not None:
        cfg["train"]["epochs"] = args.epochs
    if getattr(args, "lr", None) is not None:
        cfg["train"]["lr"] = args.lr
    if getattr(args, "no_amp", False):
        cfg["train"]["use_amp"] = False
    if getattr(args, "device", None):
        cfg["train"]["device"] = args.device
    if getattr(args, "seed", None) is not None:
        cfg["seed"] = args.seed
    return cfg


def _format_num(val, fmt=".4f"):
    return "-" if val is None else format(val, fmt)


def _cmd_download(args, cfg):
    from data.download import download_primekg

    download_primekg(cfg, force=args.force)


def _cmd_analyze(args, cfg):
    from data.analyze import run_analyze

    run_analyze(
        cfg,
        verify_checksums=args.verify_checksums,
        include_raw=args.include_raw,
        output=args.output,
        plot=args.plot,
        save_plot=args.save_plot,
    )


def _cmd_build_graph(args, cfg):
    from data.build_graph import build_hetero_graph

    build_hetero_graph(cfg)


def _cmd_split(args, cfg):
    from data.split_edges import split_edges

    split_edges(cfg, mode_override=args.mode, seed_override=args.seed)


def _cmd_train(args, cfg):
    from train.train import train_model

    _apply_train_overrides(cfg, args)
    train_model(cfg)


def _cmd_evaluate(args, cfg):
    from metric.evaluate import evaluate_model

    evaluate_model(cfg, checkpoint_path=args.checkpoint, run_dir=args.run, device_override=args.device)


def _cmd_plot(args, cfg):
    from metric.plot_report import generate_plots

    generate_plots(
        cfg,
        run=args.run,
        compare=args.compare,
        save=args.save,
        show=args.show,
        output=args.output,
    )


def _cmd_predict(args, cfg):
    from train.predict import predict_drug_adrs

    predict_drug_adrs(
        cfg,
        drug_query=args.drug,
        top_k=args.top_k,
        checkpoint_path=args.checkpoint,
        device_override=args.device,
        max_paths=args.max_paths,
    )


def _cmd_runs(args, cfg):
    from train.utils import list_runs

    runs_dir = cfg["paths"].get("runs_dir", cfg["paths"]["metric_dir"])
    records = list_runs(runs_dir)
    if not records:
        print(f"No run snapshots found in {runs_dir}.")
        return

    headers = [
        "Run ID",
        "Status",
        "Encoder",
        "Split",
        "Loss",
        "Best Ep",
        "Val AP(1:5)",
        "Test AUC",
        "Test AP",
        "Test F1",
        "MRR",
        "Hits@10",
    ]
    rows = []
    for r in records:
        rows.append([
            r["name"],
            r["status"],
            str(r["encoder"]),
            str(r["split_mode"]),
            str(r["loss"]),
            str(r["best_epoch"]) if r["best_epoch"] is not None else "-",
            _format_num(r["best_val_ap"]),
            _format_num(r["test_roc_auc_1to5"]),
            _format_num(r["test_pr_auc_1to5"]),
            _format_num(r["test_f1_1to5"]),
            _format_num(r["mrr"]),
            _format_num(r["hits10"]),
        ])

    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    fmt_line = " | ".join(f"{{:<{w}}}" for w in widths)
    sep_line = "-+-".join("-" * w for w in widths)

    print(fmt_line.format(*headers))
    print(sep_line)
    for row in rows:
        print(fmt_line.format(*row))


def _cmd_pipeline(args, cfg):
    if not args.skip_download:
        from data.download import download_primekg

        print("[Pipeline 1/6] Download PrimeKG")
        download_primekg(cfg, force=args.force_download)

    if not args.skip_build:
        from data.build_graph import build_hetero_graph

        print("[Pipeline 2/6] Build HeteroData Subgraph")
        build_hetero_graph(cfg)

    if not args.skip_split:
        from data.split_edges import split_edges

        print("[Pipeline 3/6] Leak-Free Edge Split")
        split_edges(cfg, mode_override=args.mode, seed_override=args.seed)

    from train.train import train_model
    from metric.evaluate import evaluate_model

    _apply_train_overrides(cfg, args)
    print("[Pipeline 4/6] Train Model")
    run_dir, _ = train_model(cfg)

    print("[Pipeline 5/6] Evaluate on Test")
    evaluate_model(cfg, run_dir=run_dir, device_override=args.device)

    if not args.skip_plot:
        from metric.plot_report import generate_plots

        print("[Pipeline 6/6] Generate Metric Plots")
        generate_plots(cfg, run=run_dir, save=True)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="ADR_KG — PrimeKG Heterogeneous GNN for ADR Prediction CLI",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: configs/config.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    # 1. download
    p_dl = subparsers.add_parser("download", help="Download PrimeKG (kg.csv) via PyTDC and write SHA-256 manifest")
    _add_common_config_arg(p_dl)
    p_dl.add_argument("--force", action="store_true", help="Re-download kg.csv even if already present")
    p_dl.set_defaults(func=_cmd_download)

    # 2. analyze
    p_an = subparsers.add_parser("analyze", help="Inspect PrimeKG raw/processed statistics & verify checksums")
    _add_common_config_arg(p_an)
    p_an.add_argument("--verify-checksums", action="store_true", help="Verify SHA-256 of data/raw/kg.csv against source.json")
    p_an.add_argument(
        "--include-raw",
        "--compare-raw",
        dest="include_raw",
        action="store_true",
        help="Scan raw kg.csv and include full Raw vs Filtered PrimeKG comparison",
    )
    p_an.add_argument("--output", type=Path, help="Optional JSON output path")
    p_an.add_argument("--plot", action="store_true", help="Display PrimeKG distribution charts")
    p_an.add_argument(
        "--save-plot",
        nargs="?",
        const="__DEFAULT__",
        help="Save plot PNG(s) (defaults to metric/plots/ if path omitted)",
    )
    p_an.set_defaults(func=_cmd_analyze)

    # 3. build-graph
    p_bg = subparsers.add_parser("build-graph", help="Filter PrimeKG subgraph (5 nodes, 7 relations) and build HeteroData")
    _add_common_config_arg(p_bg)
    p_bg.set_defaults(func=_cmd_build_graph)

    # 4. split
    p_sp = subparsers.add_parser("split", help="Create leak-free 80/10/10 Train/Val/Test splits and fixed negatives")
    _add_common_config_arg(p_sp)
    p_sp.add_argument("--mode", choices=["random_edge", "drug_split"], help="Override split.mode from config")
    p_sp.add_argument("--seed", type=int, help="Override seed from config")
    p_sp.set_defaults(func=_cmd_split)

    # 5. train
    p_tr = subparsers.add_parser("train", help="Train HeteroADRModel with AMP FP16 & Early Stopping")
    _add_common_config_arg(p_tr)
    p_tr.add_argument("--encoder", choices=["sage", "gatv2"], help="Override model.encoder_type")
    p_tr.add_argument("--loss", choices=["bce", "asl"], help="Override loss.type")
    p_tr.add_argument("--sampler", choices=["uniform", "degree"], help="Override sampler.mode")
    p_tr.add_argument("--epochs", type=int, help="Override train.epochs")
    p_tr.add_argument("--lr", type=float, help="Override train.lr")
    p_tr.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP")
    p_tr.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override train.device")
    p_tr.set_defaults(func=_cmd_train)

    # 6. evaluate
    p_ev = subparsers.add_parser("evaluate", help="Evaluate checkpoint on Test (ROC-AUC, PR-AUC, F1, Hits@K, MRR)")
    _add_common_config_arg(p_ev)
    p_ev.add_argument("--checkpoint", type=Path, help="Path to best_model.pt")
    p_ev.add_argument("--run", type=Path, help="Run directory or run ID inside metric/runs/")
    p_ev.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override device")
    p_ev.set_defaults(func=_cmd_evaluate)

    # 7. plot
    p_pl = subparsers.add_parser("plot", help="Plot learning curves, ROC/PR, score distribution or compare runs")
    _add_common_config_arg(p_pl)
    p_pl.add_argument("--run", type=Path, help="Run directory or run ID inside metric/runs/")
    p_pl.add_argument("--compare", nargs="+", type=Path, metavar="RUN", help="Compare two or more evaluated runs")
    mode = p_pl.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true", help="Save PNG figures to metric/plots/ (default)")
    mode.add_argument("--show", action="store_true", help="Display figures interactively")
    p_pl.add_argument("--output", type=Path, help="Custom directory to save plots")
    p_pl.set_defaults(func=_cmd_plot)

    # 8. predict
    p_pr = subparsers.add_parser("predict", help="Predict top-K novel ADRs for a drug with biological explanation paths")
    _add_common_config_arg(p_pr)
    p_pr.add_argument("--drug", required=True, help="Drug name or DrugBank ID (e.g. Metformin or DB00331)")
    p_pr.add_argument("--top-k", "--top_k", dest="top_k", type=int, help="Number of top novel ADRs to show")
    p_pr.add_argument("--checkpoint", type=Path, help="Path to best_model.pt")
    p_pr.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override device")
    p_pr.add_argument("--max-paths", type=int, help="Max biological explanation paths per predicted ADR")
    p_pr.set_defaults(func=_cmd_predict)

    # 9. runs
    p_rn = subparsers.add_parser("runs", help="List all timestamped training runs stored in metric/runs/")
    _add_common_config_arg(p_rn)
    p_rn.set_defaults(func=_cmd_runs)

    # 10. pipeline
    p_pi = subparsers.add_parser("pipeline", help="Run full end-to-end pipeline (download -> build -> split -> train -> eval -> plot)")
    _add_common_config_arg(p_pi)
    p_pi.add_argument("--skip-download", action="store_true", help="Skip PrimeKG download step")
    p_pi.add_argument("--skip-build", action="store_true", help="Skip HeteroData graph build step")
    p_pi.add_argument("--skip-split", action="store_true", help="Skip edge splitting step")
    p_pi.add_argument("--skip-plot", action="store_true", help="Skip plotting step")
    p_pi.add_argument("--force-download", action="store_true", help="Force re-download kg.csv")
    p_pi.add_argument("--mode", choices=["random_edge", "drug_split"], help="Override split.mode from config")
    p_pi.add_argument("--seed", type=int, help="Override seed from config")
    p_pi.add_argument("--encoder", choices=["sage", "gatv2"], help="Override model.encoder_type")
    p_pi.add_argument("--loss", choices=["bce", "asl"], help="Override loss.type")
    p_pi.add_argument("--sampler", choices=["uniform", "degree"], help="Override sampler.mode")
    p_pi.add_argument("--epochs", type=int, help="Override train.epochs")
    p_pi.add_argument("--lr", type=float, help="Override train.lr")
    p_pi.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP")
    p_pi.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override train.device")
    p_pi.set_defaults(func=_cmd_pipeline)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    from train.utils import load_config

    cfg = load_config(args.config)
    args.func(args, cfg)


if __name__ == "__main__":
    main()
