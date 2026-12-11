"""Phase 6.2: Plot training curves, ROC/PR curves, score distributions, and multi-run comparisons."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from train.utils import find_latest_run, load_config, load_json, resolve_path, resolve_run_dir

sns.set_theme(style="whitegrid", palette="muted")

COLOR_POS = "#077A72"
COLOR_NEG = "#D18B36"
COLOR_1TO1 = "#2b5c8f"
COLOR_1TO5 = "#d9534f"
INK = "#172C41"


def finish_figure(fig, path):
    try:
        if path is None:
            plt.show()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300)
            print(f"Saved: {path}")
    finally:
        plt.close(fig)


def plot_learning_curves(history_csv, best_epoch=None, save_path=None):
    df = pd.read_csv(history_csv)
    if df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), layout="constrained")
    epochs = df["epoch"].to_numpy()

    # Left: Train Loss & Learning Rate
    l1 = ax1.plot(epochs, df["train_loss"], color=COLOR_1TO5, linewidth=2.2, marker="o", markersize=3, label="Train Loss")
    ax1.set_xlabel("Epoch", fontweight="bold")
    ax1.set_ylabel("Loss", color=COLOR_1TO5, fontweight="bold")
    ax1.set_title("Training Loss & Learning Rate Schedule", color=INK, fontweight="bold")

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(epochs, df["lr"], color="#5c6bc0", linestyle="--", linewidth=1.8, label="Learning Rate")
    ax1_r.set_ylabel("Learning Rate", color="#5c6bc0", fontweight="bold")
    ax1_r.grid(False)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)

    # Right: Validation ROC-AUC & PR-AUC (1:1 and 1:5)
    if "val_auc_1to1" in df and df["val_auc_1to1"].notna().any():
        ax2.plot(epochs, df["val_auc_1to1"], color=COLOR_1TO1, linestyle="--", linewidth=1.8, label="Val ROC-AUC (1:1)")
    if "val_ap_1to1" in df and df["val_ap_1to1"].notna().any():
        ax2.plot(epochs, df["val_ap_1to1"], color=COLOR_1TO1, linewidth=2.2, label="Val PR-AUC (1:1)")
    if "val_auc_1to5" in df and df["val_auc_1to5"].notna().any():
        ax2.plot(epochs, df["val_auc_1to5"], color=COLOR_POS, linestyle="--", linewidth=1.8, label="Val ROC-AUC (1:5)")
    if "val_ap_1to5" in df and df["val_ap_1to5"].notna().any():
        ax2.plot(epochs, df["val_ap_1to5"], color=COLOR_POS, linewidth=2.4, label="Val PR-AUC (1:5)")

    if best_epoch is not None and best_epoch > 0:
        ax2.axvline(best_epoch, color="#2ca02c", linestyle=":", linewidth=2.0, label=f"Best Checkpoint (Ep {best_epoch})")

    ax2.set_xlabel("Epoch", fontweight="bold")
    ax2.set_ylabel("Score (0.0 - 1.0)", fontweight="bold")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("Validation ROC-AUC & PR-AUC Curves", color=INK, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, fontsize=9)

    finish_figure(fig, save_path)


def plot_roc_pr_curves(npz_path, test_metrics, save_path=None):
    preds = np.load(npz_path)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14.5, 5.6), layout="constrained")

    configs = [("1:1", "1to1", COLOR_1TO1), ("1:5", "1to5", COLOR_POS)]
    for label_ratio, suffix, color in configs:
        y_key, s_key = f"y_{suffix}", f"s_{suffix}"
        if y_key not in preds or s_key not in preds:
            continue
        y_true = preds[y_key]
        y_score = preds[s_key]

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_val = roc_auc_score(y_true, y_score)
        ax_roc.plot(fpr, tpr, color=color, linewidth=2.3, label=f"Neg Ratio {label_ratio} (AUC = {roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap_val = average_precision_score(y_true, y_score)
        ax_pr.plot(rec, prec, color=color, linewidth=2.3, label=f"Neg Ratio {label_ratio} (AP = {ap_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6, label="Random Baseline")
    ax_roc.set_xlabel("False Positive Rate", fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontweight="bold")
    ax_roc.set_title(
        f"Test ROC Curves ({test_metrics.get('encoder_type', '')} / {test_metrics.get('split_mode', '')})",
        color=INK,
        fontweight="bold",
    )
    ax_roc.legend(loc="lower right", frameon=True)

    ax_pr.set_xlabel("Recall", fontweight="bold")
    ax_pr.set_ylabel("Precision", fontweight="bold")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_title(
        f"Test Precision-Recall Curves ({test_metrics.get('encoder_type', '')} / {test_metrics.get('split_mode', '')})",
        color=INK,
        fontweight="bold",
    )
    ax_pr.legend(loc="lower left", frameon=True)

    finish_figure(fig, save_path)


def plot_score_distribution(npz_path, test_metrics, save_path=None):
    preds = np.load(npz_path)
    available = [(lbl, suf) for lbl, suf in (("1:1", "1to1"), ("1:5", "1to5")) if f"y_{suf}" in preds]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(7.2 * len(available), 5.2), layout="constrained")
    if len(available) == 1:
        axes = [axes]

    for ax, (label_ratio, suffix) in zip(axes, available):
        y_true = preds[f"y_{suffix}"]
        y_score = preds[f"s_{suffix}"]
        pos_s = y_score[y_true == 1]
        neg_s = y_score[y_true == 0]

        sns.histplot(
            pos_s,
            bins=35,
            stat="density",
            kde=True,
            color=COLOR_POS,
            alpha=0.45,
            label=f"Positive (n={len(pos_s):,}, mean={pos_s.mean():.3f})",
            ax=ax,
        )
        sns.histplot(
            neg_s,
            bins=35,
            stat="density",
            kde=True,
            color=COLOR_NEG,
            alpha=0.45,
            label=f"Negative (n={len(neg_s):,}, mean={neg_s.mean():.3f})",
            ax=ax,
        )

        tau = test_metrics["pair_metrics"].get(label_ratio, {}).get("optimal_threshold_from_val")
        if tau is not None:
            ax.axvline(tau, color="#172C41", linestyle="--", linewidth=2.0, label=f"Optimal Val tau* = {tau:.4f}")

        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Predicted Probability", fontweight="bold")
        ax.set_ylabel("Density", fontweight="bold")
        ax.set_title(f"Test Score Distribution (Neg Ratio {label_ratio})", color=INK, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5)

    finish_figure(fig, save_path)


def plot_run_comparison(run_dirs, save_path=None):
    """Compare multiple runs in metric/runs/ across ROC-AUC, PR-AUC, F1 (1:5) and MRR, Hits@10, Hits@50."""
    entries = {}
    for idx, rdir in enumerate(run_dirs, start=1):
        rdir = Path(rdir).resolve()
        mfile = rdir / "test_metrics.json"
        if not mfile.is_file():
            raise FileNotFoundError(
                f"Run is missing test_metrics.json: {rdir}. Run 'python main.py evaluate --run {rdir.name}' first."
            )
        tm = load_json(mfile)
        label = f"{tm.get('encoder_type', '?')} | {tm.get('split_mode', '?')} | {tm.get('loss_type', '?')}"
        if label in entries:
            label = f"{label} (#{idx})"
        p5 = tm["pair_metrics"].get("1:5") or next(iter(tm["pair_metrics"].values()))
        rk = tm["ranking_metrics"]
        entries[label] = {
            "ROC-AUC (1:5)": p5["test_roc_auc"],
            "PR-AUC (1:5)": p5["test_pr_auc"],
            "F1 (1:5)": p5["test_f1"],
            "MRR": rk["mrr"],
            "Hits@10": rk.get("hits@10", 0.0),
            "Hits@50": rk.get("hits@50", 0.0),
        }

    metric_names = list(next(iter(entries.values())).keys())
    x = np.arange(len(metric_names))
    n_runs = len(entries)
    width = 0.8 / max(n_runs, 1)
    colors = ["#077A72", "#D18B36", "#2b5c8f", "#d9534f", "#5c6bc0"]

    fig, ax = plt.subplots(figsize=(12.5, 5.6), layout="constrained")
    for i, (r_label, vals) in enumerate(entries.items()):
        offset = (i - (n_runs - 1) / 2) * width
        scores = [vals[m] for m in metric_names]
        bars = ax.bar(x + offset, scores, width, label=r_label, color=colors[i % len(colors)], edgecolor="black", alpha=0.9)
        for bar, sc in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2.0, sc + 0.015, f"{sc:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("ADR_KG Multi-Run Test Benchmark Comparison", color=INK, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    finish_figure(fig, save_path)


def generate_plots(cfg, run=None, compare=None, save=False, show=False, output=None):
    runs_dir = cfg["paths"].get("runs_dir", cfg["paths"]["metric_dir"])
    save_dir = (resolve_path(output) if output else resolve_path(cfg["paths"]["plots_dir"])) if (save or not show) else None

    if compare:
        resolved_runs = [resolve_run_dir(r, runs_dir) for r in compare]
        out = (save_dir / "run_comparison.png") if save_dir else None
        plot_run_comparison(resolved_runs, save_path=out)
        return

    run_dir = resolve_run_dir(run, runs_dir) if run is not None else None
    if run_dir is not None:
        hist_csv = run_dir / "train_history.csv"
        metrics_json = run_dir / "test_metrics.json"
        preds_npz = run_dir / "test_predictions.npz"
        summary_json = run_dir / "summary.json"
    else:
        hist_csv = resolve_path(cfg["paths"]["train_history_csv"])
        metrics_json = resolve_path(cfg["paths"]["test_metrics_json"])
        preds_npz = resolve_path(
            cfg["paths"].get("test_predictions_npz", Path(cfg["paths"]["latest_dir"]) / "test_predictions.npz")
        )
        latest = find_latest_run(runs_dir)
        summary_json = (latest / "summary.json") if latest else None

    best_epoch = load_json(summary_json).get("best_epoch") if summary_json and summary_json.is_file() else None
    if not hist_csv.is_file():
        raise FileNotFoundError(f"Training history CSV not found: {hist_csv}. Run 'python main.py train' first.")
    plot_learning_curves(hist_csv, best_epoch=best_epoch, save_path=(save_dir / "learning_curves.png") if save_dir else None)

    if metrics_json.is_file() and preds_npz.is_file():
        test_metrics = load_json(metrics_json)
        plot_roc_pr_curves(preds_npz, test_metrics, save_path=(save_dir / "roc_pr_curves.png") if save_dir else None)
        plot_score_distribution(preds_npz, test_metrics, save_path=(save_dir / "score_distribution.png") if save_dir else None)
    else:
        print("Note: test_metrics.json / test_predictions.npz not found yet; run 'python main.py evaluate' to plot ROC/PR and score distributions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--run", type=Path, help="Optional metric/runs/<run_id> directory or run name")
    parser.add_argument("--compare", nargs="+", type=Path, metavar="RUN", help="Compare two or more evaluated runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true", help="Save PNG figures to metric/plots/ (default)")
    mode.add_argument("--show", action="store_true", help="Display figures interactively")
    parser.add_argument("--output", type=Path, help="Custom directory to save plots")
    args = parser.parse_args()

    cfg = load_config(args.config)
    generate_plots(cfg, run=args.run, compare=args.compare, save=args.save, show=args.show, output=args.output)


if __name__ == "__main__":
    main()
