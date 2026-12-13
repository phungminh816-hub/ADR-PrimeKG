"""Plot 3-stage PrimeKG analysis: (1) Raw PrimeKG, (2) Filtered Subgraph, and (3) Comparison."""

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


def _finish_figure(fig):
    try:
        plt.show()
    finally:
        plt.close(fig)


def plot_raw_primekg(report):
    """Stage 1: Display all raw PrimeKG node types and all raw graph relations."""
    raw = report.get("raw_primekg")
    if not raw:
        return

    raw_nodes = raw["raw_node_counts"]
    raw_rels = raw["raw_relation_counts"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(17.5, 9.2),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
        layout="constrained",
    )
    fig.suptitle(
        "Stage 1 | Raw PrimeKG Overview (All Node Types & All Relations)",
        color=INK,
        fontsize=14,
        weight="bold",
    )

    # Left panel: all raw node types
    nts = list(raw_nodes.keys())
    nvals = [raw_nodes[nt] for nt in nts]
    bars1 = ax1.barh(nts, nvals, color=POSITIVE, height=0.6)
    ax1.invert_yaxis()
    ax1.bar_label(bars1, labels=[f"{v:,}" for v in nvals], padding=4, fontsize=8.5, color=INK)
    ax1.set_xlim(0, max(nvals) * 1.24)
    ax1.set_title(
        f"All {raw['raw_num_node_types']} Raw Node Types ({raw['raw_total_nodes']:,} Unique Nodes)",
        loc="left",
        color=INK,
        fontweight="bold",
    )
    ax1.set_xlabel("Unique Node Count")
    ax1.grid(axis="x", color=GRID)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right panel: all raw graph relations
    rels = list(raw_rels.keys())
    rvals = [raw_rels[r] for r in rels]
    rcolors = [NEGATIVE if r == "drug_effect" else POSITIVE for r in rels]
    bars2 = ax2.barh(rels, rvals, color=rcolors, height=0.68)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlim(max(min(rvals) * 0.4, 1), max(rvals) * 6.5)
    ax2.bar_label(bars2, labels=[f"{v:,}" for v in rvals], padding=4, fontsize=7.8, color=INK)
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.set_title(
        f"All {raw['raw_num_relations']} Raw Relations ({raw['raw_rows_total']:,} Directed Rows)",
        loc="left",
        color=INK,
        fontweight="bold",
    )
    ax2.set_xlabel("Directed Row Count in kg.csv (Log10 Scale)")
    ax2.legend(
        handles=[
            Patch(facecolor=NEGATIVE, label="Target Relation (drug_effect)"),
            Patch(facecolor=POSITIVE, label="Other Raw Relations"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=8.5,
    )
    ax2.grid(axis="x", color=GRID)
    ax2.spines[["top", "right"]].set_visible(False)

    _finish_figure(fig)


def plot_kg_balance(cfg, report):
    """Stage 2: Display the filtered PrimeKG ADR subgraph (nodes, edges, ADR degree skew)."""
    graph_pt = resolve_path(cfg["paths"]["graph_pt"])
    id_maps_path = resolve_path(cfg["paths"]["id_maps_json"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    fig.suptitle(
        "Stage 2 | Filtered PrimeKG ADR Subgraph (Nodes, Edges & ADR Degree Skew)",
        color=INK,
        fontsize=14,
        weight="bold",
    )

    if "processed_graph" in report:
        stats = report["processed_graph"]
        node_counts = stats["node_counts"]
        edge_counts = {k.split(",")[1].strip(): v for k, v in stats["edge_counts"].items()}
    else:
        raw = report.get("raw_primekg", {})
        node_counts = {}
        edge_counts = raw.get("filtered_relation_row_counts", report.get("filtered_relation_row_counts", {}))

    # Panel 1: Filtered node counts
    ax1 = axes[0]
    if node_counts:
        nts = list(node_counts.keys())
        vals = list(node_counts.values())
        bars = ax1.barh(nts, vals, color=POSITIVE, height=0.6)
        ax1.invert_yaxis()
        ax1.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=4, fontsize=8.5)
        ax1.set_xlim(0, max(vals) * 1.24)
    else:
        ax1.text(0.5, 0.5, "Run build-graph to compute node statistics", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("Filtered Node Count by Type", loc="left", color=INK, fontweight="bold")
    ax1.set_xlabel("Unique Node Count")
    ax1.grid(axis="x", color=GRID)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel 2: Filtered edge counts
    ax2 = axes[1]
    if edge_counts:
        rels = list(edge_counts.keys())
        evals = list(edge_counts.values())
        colors = [NEGATIVE if r == "drug_effect" else POSITIVE for r in rels]
        bars = ax2.barh(rels, evals, color=colors, height=0.6)
        ax2.invert_yaxis()
        ax2.bar_label(bars, labels=[f"{v:,}" for v in evals], padding=4, fontsize=8.5)
        ax2.set_xlim(0, max(evals) * 1.26)
    ax2.set_title("Filtered Edge Count by Relation", loc="left", color=INK, fontweight="bold")
    ax2.set_xlabel("Unique Edge Count")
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

    _finish_figure(fig)


def plot_raw_vs_filtered(report):
    """Stage 3: Side-by-side comparison between raw PrimeKG and filtered HeteroData subgraph."""
    raw = report.get("raw_primekg")
    proc = report.get("processed_graph")
    if not raw or not proc:
        return

    comp = report.get("comparison", {}).get("summary", {})
    per_rel = report.get("comparison", {}).get("per_relation", {})

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), layout="constrained")
    fig.suptitle(
        "Stage 3 | Raw PrimeKG vs. Filtered Subgraph Comparison",
        color=INK,
        fontsize=14,
        weight="bold",
    )

    # Panel 1: Unique nodes per raw node type (Raw vs Filtered)
    ax1 = axes[0]
    raw_nodes = raw["raw_node_counts"]
    proc_nodes = proc["node_counts"]
    nts = list(raw_nodes.keys())
    raw_vals = [raw_nodes[nt] for nt in nts]
    filt_vals = [int(proc_nodes.get(nt, 0)) for nt in nts]

    y1 = np.arange(len(nts))
    h1 = 0.38
    b_raw = ax1.barh(y1 - h1 / 2, raw_vals, height=h1, color=MUTED_BAR, label="Raw PrimeKG")
    b_flt = ax1.barh(y1 + h1 / 2, filt_vals, height=h1, color=POSITIVE, label="Filtered Subgraph")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(nts, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.bar_label(b_raw, labels=[f"{v:,}" for v in raw_vals], padding=3, fontsize=7.5, color=MUTED)
    ax1.bar_label(b_flt, labels=[f"{v:,}" if v > 0 else "dropped" for v in filt_vals], padding=3, fontsize=7.5, color=INK)
    ax1.set_xlim(0, max(raw_vals) * 1.28)
    ax1.set_title("Node Retention (10 Raw -> 5 Kept Types)", loc="left", color=INK, fontweight="bold")
    ax1.set_xlabel("Unique Node Count")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax1.grid(axis="x", color=GRID)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel 2: Retained relations (Raw directed rows vs Final unique edges)
    ax2 = axes[1]
    kept_rels = sorted(
        (r for r, info in per_rel.items() if info["status"] == "kept"),
        key=lambda r: per_rel[r]["raw_directed_rows"],
        reverse=True,
    )
    raw_rvals = [per_rel[r]["raw_directed_rows"] for r in kept_rels]
    flt_rvals = [per_rel[r]["filtered_unique_edges"] for r in kept_rels]

    y2 = np.arange(len(kept_rels))
    h2 = 0.38
    br_raw = ax2.barh(y2 - h2 / 2, raw_rvals, height=h2, color=MUTED_BAR, label="Raw Directed Rows")
    br_flt = ax2.barh(y2 + h2 / 2, flt_rvals, height=h2, color=POSITIVE, label="Unique Subgraph Edges")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(kept_rels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlim(max(min(flt_rvals) * 0.4, 1), max(raw_rvals) * 6.0)
    ax2.bar_label(br_raw, labels=[f"{v:,}" for v in raw_rvals], padding=3, fontsize=7.5, color=MUTED)
    ax2.bar_label(br_flt, labels=[f"{v:,}" for v in flt_rvals], padding=3, fontsize=7.5, color=INK)
    ax2.set_title("Kept Relations: Raw Rows vs. Unique Edges", loc="left", color=INK, fontweight="bold")
    ax2.set_xlabel("Count (Log10 Scale)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.grid(axis="x", color=GRID)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel 3: Filtering & deduplication funnel
    ax3 = axes[2]
    stages = ["Raw Directed\nRows", "Schema-Matched\nRows", "Unique Subgraph\nEdges"]
    counts = [raw["raw_rows_total"], raw["filtered_matched_rows_total"], int(proc["total_edges"])]
    stage_colors = [MUTED_BAR, "#5c8d89", POSITIVE]

    bars3 = ax3.barh(stages, counts, color=stage_colors, height=0.5)
    ax3.invert_yaxis()
    ax3.set_xscale("log")
    ax3.set_xlim(min(counts) * 0.35, max(counts) * 8.5)

    labels3 = [
        f"{counts[0]:,} (100%)",
        f"{counts[1]:,} ({100.0 * counts[1] / counts[0]:.1f}%)",
        f"{counts[2]:,} ({100.0 * counts[2] / counts[0]:.1f}%)",
    ]
    ax3.bar_label(bars3, labels=labels3, padding=4, fontsize=8.5, color=INK)

    if comp:
        summary_note = (
            f"Node types : {comp['raw_node_types']} -> {comp['filtered_node_types']}\n"
            f"Relations  : {comp['raw_relations']} -> {comp['filtered_relations']}\n"
            f"Nodes      : {comp['raw_unique_nodes']:,} -> {comp['filtered_unique_nodes']:,} ({comp['node_retention_pct']:.1f}%)\n"
            f"Missing IDs: {comp.get('raw_missing_id_rows', 0):,} | Self-loops: {comp.get('raw_self_loop_rows', 0):,}"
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

    _finish_figure(fig)
