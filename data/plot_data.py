"""Plot PrimeKG subgraph composition, ADR degree distribution, and Raw vs Filtered comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from train.utils import resolve_path

POSITIVE = "#077A72"
NEGATIVE = "#D18B36"
INK = "#172C41"
MUTED = "#43586E"
MUTED_BAR = "#B8C5D0"
GRID = "#DDE6ED"


def _finish_figure(fig, save_path):
    try:
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300)
            print(f"Saved: {save_path}")
        else:
            plt.show()
    finally:
        plt.close(fig)


def show_or_save_kg_balance(cfg, report, save_path=None):
    graph_pt = resolve_path(cfg["paths"]["graph_pt"])
    id_maps_path = resolve_path(cfg["paths"]["id_maps_json"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    fig.suptitle("PrimeKG ADR Subgraph | Node, Edge & ADR Degree Distribution", color=INK, fontsize=14, weight="bold")

    if "processed_graph" in report:
        stats = report["processed_graph"]
        node_counts = stats["node_counts"]
        edge_counts = {k.split(",")[1].strip(): v for k, v in stats["edge_counts"].items()}
    else:
        raw = report.get("raw_primekg", {})
        node_counts = {}
        edge_counts = raw.get("filtered_relation_row_counts", report.get("filtered_relation_row_counts", {}))

    # Panel 1: Node counts
    ax1 = axes[0]
    if node_counts:
        nts = list(node_counts.keys())
        vals = list(node_counts.values())
        bars = ax1.barh(nts, vals, color=POSITIVE, height=0.6)
        ax1.invert_yaxis()
        ax1.bar_label(bars, fmt="%d", padding=4, fontsize=8.5)
        ax1.set_xlim(0, max(vals) * 1.22)
    else:
        ax1.text(0.5, 0.5, "Run build-graph to compute node statistics", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("Node Count by Type", loc="left", color=INK, fontweight="bold")
    ax1.grid(axis="x", color=GRID)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel 2: Edge counts
    ax2 = axes[1]
    if edge_counts:
        rels = list(edge_counts.keys())
        evals = list(edge_counts.values())
        colors = [NEGATIVE if r == "drug_effect" else POSITIVE for r in rels]
        bars = ax2.barh(rels, evals, color=colors, height=0.6)
        ax2.invert_yaxis()
        ax2.bar_label(bars, fmt="%d", padding=4, fontsize=8.5)
        ax2.set_xlim(0, max(evals) * 1.24)
    ax2.set_title("Edge Count by Relation", loc="left", color=INK, fontweight="bold")
    ax2.grid(axis="x", color=GRID)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel 3: Degree distribution of drug_effect phenotypes
    ax3 = axes[2]
    if graph_pt.is_file() and id_maps_path.is_file():
        data = torch.load(graph_pt, map_location="cpu", weights_only=False)
        ei = data["drug", "drug_effect", "effect/phenotype"].edge_index
        deg = torch.bincount(ei[1], minlength=data["effect/phenotype"].num_nodes).numpy()
        sorted_deg = np.sort(deg[deg > 0])
        ax3.plot(np.arange(1, len(sorted_deg) + 1), sorted_deg, color=NEGATIVE, linewidth=2)
        ax3.fill_between(np.arange(1, len(sorted_deg) + 1), sorted_deg, color=NEGATIVE, alpha=0.15)
        ax3.set_title("ADR Degree Distribution (Imbalance)", loc="left", color=INK, fontweight="bold")
        ax3.set_xlabel("Phenotype Rank by Linked Drug Count")
        ax3.set_ylabel("Number of drug_effect Edges")
        ax3.yaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax3.text(0.5, 0.5, "Run build-graph to view ADR degree distribution", ha="center", va="center", transform=ax3.transAxes)
    ax3.grid(axis="y", color=GRID)
    ax3.spines[["top", "right"]].set_visible(False)

    _finish_figure(fig, save_path)


def show_or_save_raw_vs_filtered(report, save_path=None):
    """Plot 3-panel comparison between raw PrimeKG and the filtered ADR HeteroData subgraph."""
    raw = report.get("raw_primekg")
    if not raw:
        return

    proc = report.get("processed_graph")
    comp = report.get("comparison", {}).get("summary", {})

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), layout="constrained")
    fig.suptitle(
        "PrimeKG Input Data Audit | Raw Knowledge Graph vs. Filtered ADR Subgraph",
        color=INK,
        fontsize=14,
        weight="bold",
    )

    # Panel 1: Unique nodes per raw node type (Raw vs Filtered)
    ax1 = axes[0]
    raw_nodes = raw["raw_node_counts"]
    proc_nodes = proc["node_counts"] if proc else {}
    nts = list(raw_nodes.keys())
    raw_vals = [raw_nodes[nt] for nt in nts]
    filt_vals = [int(proc_nodes.get(nt, 0)) for nt in nts]

    y = np.arange(len(nts))
    h = 0.38
    b_raw = ax1.barh(y - h / 2, raw_vals, height=h, color=MUTED_BAR, label="Raw PrimeKG")
    b_flt = ax1.barh(y + h / 2, filt_vals, height=h, color=POSITIVE, label="Filtered Subgraph")
    ax1.set_yticks(y)
    ax1.set_yticklabels(nts, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.bar_label(b_raw, labels=[f"{v:,}" for v in raw_vals], padding=3, fontsize=7.5, color=MUTED)
    ax1.bar_label(b_flt, labels=[f"{v:,}" if v > 0 else "dropped" for v in filt_vals], padding=3, fontsize=7.5, color=INK)
    ax1.set_xlim(0, max(raw_vals) * 1.28)
    ax1.set_title("Unique Nodes by Type (Raw vs. Filtered)", loc="left", color=INK, fontweight="bold")
    ax1.set_xlabel("Unique Node Count")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax1.grid(axis="x", color=GRID)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel 2: Top 15 raw PrimeKG relations by directed row count
    ax2 = axes[1]
    raw_rels = raw["raw_relation_counts"]
    top_rels = list(raw_rels.keys())[:15]
    top_vals = [raw_rels[r] for r in top_rels]
    kept_set = set(raw["filtered_relation_row_counts"].keys())
    rel_colors = [
        NEGATIVE if r == "drug_effect" else (POSITIVE if r in kept_set else MUTED_BAR)
        for r in top_rels
    ]
    bars2 = ax2.barh(top_rels, top_vals, color=rel_colors, height=0.65)
    ax2.invert_yaxis()
    ax2.bar_label(bars2, labels=[f"{v:,}" for v in top_vals], padding=3, fontsize=7.5)
    ax2.set_xlim(0, max(top_vals) * 1.30)
    ax2.set_title(f"Top {len(top_rels)} of {raw['raw_num_relations']} Raw Relations (Directed Rows)", loc="left", color=INK, fontweight="bold")
    ax2.set_xlabel("Row Count in kg.csv")
    ax2.legend(
        handles=[
            Patch(facecolor=NEGATIVE, label="Target (drug_effect)"),
            Patch(facecolor=POSITIVE, label="Kept Context Relation"),
            Patch(facecolor=MUTED_BAR, label="Dropped Relation"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=8,
    )
    ax2.grid(axis="x", color=GRID)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel 3: Filtering & deduplication funnel
    ax3 = axes[2]
    stages = ["Raw Directed\nRows", "Schema-Matched\nRows"]
    counts = [raw["raw_rows_total"], raw["filtered_matched_rows_total"]]
    stage_colors = [MUTED_BAR, "#5c8d89"]
    if proc is not None:
        stages.append("Unique Subgraph\nEdges")
        counts.append(int(proc["total_edges"]))
        stage_colors.append(POSITIVE)

    bars3 = ax3.barh(stages, counts, color=stage_colors, height=0.5)
    ax3.invert_yaxis()
    ax3.set_xscale("log")
    ax3.set_xlim(min(counts) * 0.35, max(counts) * 8.0)

    labels3 = [f"{counts[0]:,} (100%)", f"{counts[1]:,} ({100.0 * counts[1] / counts[0]:.1f}%)"]
    if proc is not None:
        labels3.append(f"{counts[2]:,} ({100.0 * counts[2] / counts[0]:.1f}%)")
    ax3.bar_label(bars3, labels=labels3, padding=4, fontsize=8.5, color=INK)

    if comp:
        summary_note = (
            f"Node types: {comp['raw_node_types']} -> {comp['filtered_node_types']}\n"
            f"Relations : {comp['raw_relations']} -> {comp['filtered_relations']}\n"
            f"Nodes     : {comp['raw_unique_nodes']:,} -> {comp['filtered_unique_nodes']:,} ({comp['node_retention_pct']:.1f}%)"
        )
        ax3.text(
            0.03,
            0.06,
            summary_note,
            transform=ax3.transAxes,
            fontsize=8.5,
            color=INK,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F4F7FA", "edgecolor": GRID},
        )

    ax3.set_title("Filtering & Deduplication Funnel (Log Scale)", loc="left", color=INK, fontweight="bold")
    ax3.set_xlabel("Count (Log10 Scale)")
    ax3.grid(axis="x", color=GRID)
    ax3.spines[["top", "right"]].set_visible(False)

    _finish_figure(fig, save_path)
