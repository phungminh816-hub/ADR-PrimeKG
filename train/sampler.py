"""Phase 4.2: Dynamic negative sampler per training epoch (uniform or degree-weighted)."""

import numpy as np
import torch


class DynamicNegativeSampler:
    """Sample unobserved (drug, phenotype) negative pairs per epoch avoiding training positives."""

    def __init__(
        self,
        train_pos_edge_index,
        num_drugs,
        num_phenotypes,
        neg_ratio=5,
        mode="degree",
        degree_power=0.75,
        seed=42,
    ):
        if mode not in ("uniform", "degree"):
            raise ValueError(f"Unsupported sampler mode: {mode}")
        self.num_drugs = int(num_drugs)
        self.num_phenotypes = int(num_phenotypes)
        self.neg_ratio = int(neg_ratio)
        self.mode = mode
        self.rng = np.random.default_rng(seed)

        u = train_pos_edge_index[0].detach().cpu().numpy().astype(np.int64)
        v = train_pos_edge_index[1].detach().cpu().numpy().astype(np.int64)
        self.pos_keys_sorted = np.sort(u * self.num_phenotypes + v)

        if mode == "degree":
            deg = np.bincount(v, minlength=self.num_phenotypes).astype(np.float64) + 1.0
            weights = np.power(deg, degree_power)
            self.probs = weights / weights.sum()
        else:
            self.probs = None

    def sample(self, pos_edge_index, device=None):
        pos_u = pos_edge_index[0].detach().cpu().numpy().astype(np.int64)
        neg_u = np.repeat(pos_u, self.neg_ratio)
        total = len(neg_u)
        neg_v = np.empty(total, dtype=np.int64)

        pending = np.arange(total, dtype=np.int64)
        while len(pending) > 0:
            if self.probs is not None:
                cand_v = self.rng.choice(self.num_phenotypes, size=len(pending), replace=True, p=self.probs)
            else:
                cand_v = self.rng.integers(0, self.num_phenotypes, size=len(pending), dtype=np.int64)
            cand_keys = neg_u[pending] * self.num_phenotypes + cand_v
            idx = np.searchsorted(self.pos_keys_sorted, cand_keys)
            in_bounds = idx < len(self.pos_keys_sorted)
            collided = np.zeros(len(pending), dtype=bool)
            collided[in_bounds] = self.pos_keys_sorted[idx[in_bounds]] == cand_keys[in_bounds]

            accepted = ~collided
            neg_v[pending[accepted]] = cand_v[accepted]
            pending = pending[collided]

        arr = np.vstack([neg_u, neg_v])
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).long()
        return tensor.to(device) if device is not None else tensor
