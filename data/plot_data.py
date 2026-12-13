"""Plot PrimeKG subgraph composition and ADR degree distribution (preserving palette)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

from train.utils import resolve_path

POSITIVE = "#077A72"
NEGATIVE = "#D18B36"
INK = "#172C41"
MUTED = "#43586E"
GRID = "#DDE6ED"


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
        node_counts = {}
        edge_counts = report.get("filtered_relation_row_counts", {})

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
