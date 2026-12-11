"""Phase 4.1: Heterogeneous GNN Encoder (SAGEConv / GATv2Conv) + DistMult Decoder."""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, HeteroConv, SAGEConv


class HeteroADRModel(nn.Module):
    """Encoder-Decoder heterogeneous GNN for (drug, drug_effect, effect/phenotype) link prediction."""

    def __init__(
        self,
        node_counts,
        edge_types,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3,
        encoder_type="sage",
        gat_heads=4,
        use_residual=True,
    ):
        super().__init__()
        self.node_types = list(node_counts.keys())
        self.edge_types = [tuple(et) for et in edge_types]
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.encoder_type = encoder_type
        self.use_residual = use_residual

        if encoder_type == "gatv2" and hidden_dim % gat_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by gat_heads ({gat_heads}).")

        self.embeddings = nn.ModuleDict({
            nt: nn.Embedding(count, hidden_dim) for nt, count in node_counts.items()
        })
        for emb in self.embeddings.values():
            nn.init.xavier_uniform_(emb.weight)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()

        for _ in range(num_layers):
            conv_dict = {}
            for et in self.edge_types:
                if encoder_type == "sage":
                    conv_dict[et] = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
                elif encoder_type == "gatv2":
                    conv_dict[et] = GATv2Conv(
                        (hidden_dim, hidden_dim),
                        hidden_dim // gat_heads,
                        heads=gat_heads,
                        add_self_loops=False,
                        dropout=dropout,
                    )
                else:
                    raise ValueError(f"Unsupported encoder_type: {encoder_type}")

            self.convs.append(HeteroConv(conv_dict, aggr="sum"))
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types}))
            self.acts.append(nn.GELU())
            self.drops.append(nn.Dropout(dropout))

        # Diagonal relation weight for DistMult scoring of drug_effect
        self.rel_weight = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.rel_weight, mean=0.0, std=1.0 / (hidden_dim ** 0.5))

    def encode(self, edge_index_dict):
        x_dict = {nt: self.embeddings[nt].weight for nt in self.node_types}
        for layer_idx in range(self.num_layers):
            out_dict = self.convs[layer_idx](x_dict, edge_index_dict)
            next_dict = {}
            for nt in self.node_types:
                h = out_dict.get(nt, x_dict[nt])
                h = self.norms[layer_idx][nt](h)
                h = self.acts[layer_idx](h)
                h = self.drops[layer_idx](h)
                if self.use_residual:
                    h = h + x_dict[nt]
                next_dict[nt] = h
            x_dict = next_dict
        return x_dict

    def decode(self, z_dict, edge_index, chunk_size=65536):
        """Compute DistMult logits in chunks to keep VRAM usage low on 6GB GPUs."""
        h_drugs = z_dict["drug"]
        h_phenos = z_dict["effect/phenotype"]
        src = edge_index[0]
        dst = edge_index[1]
        total = src.size(0)
        if total <= chunk_size:
            return (h_drugs[src] * self.rel_weight * h_phenos[dst]).sum(dim=-1)
        chunks = []
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            s_idx = src[start:end]
            d_idx = dst[start:end]
            chunks.append((h_drugs[s_idx] * self.rel_weight * h_phenos[d_idx]).sum(dim=-1))
        return torch.cat(chunks, dim=0)

    def score_all_phenotypes(self, z_dict, drug_indices):
        """Return DistMult logits of shape [len(drug_indices), num_phenotypes]."""
        h_u = z_dict["drug"][drug_indices] * self.rel_weight
        h_v = z_dict["effect/phenotype"]
        return h_u @ h_v.t()
