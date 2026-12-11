"""Phase 7: Predict top-K novel ADRs for a drug and trace 2-hop / 3-hop biological explanation paths."""

import argparse
import difflib
from collections import defaultdict
from pathlib import Path

import torch

from train.model import HeteroADRModel
from train.utils import load_config, load_json, resolve_device, resolve_path


def resolve_drug_query(query, drug_maps):
    id2idx = drug_maps["id2idx"]
    idx2id = drug_maps["idx2id"]
    idx2name = drug_maps["idx2name"]

    if query in id2idx:
        idx = id2idx[query]
        return idx, idx2id[idx], idx2name[idx]

    q_lower = query.strip().lower()
    exact_matches = [i for i, name in enumerate(idx2name) if name.lower() == q_lower]
    if len(exact_matches) == 1:
        idx = exact_matches[0]
        return idx, idx2id[idx], idx2name[idx]

    sub_matches = [i for i, name in enumerate(idx2name) if q_lower in name.lower()]
    if len(sub_matches) == 1:
        idx = sub_matches[0]
        return idx, idx2id[idx], idx2name[idx]

    if len(sub_matches) > 1:
        preview = ", ".join(f"{idx2name[i]} ({idx2id[i]})" for i in sub_matches[:8])
        raise ValueError(f"Ambiguous drug query {query!r}. Matches: {preview}")

    suggestions = difflib.get_close_matches(query, idx2name, n=5, cutoff=0.4)
    hint = f" Closest matches: {', '.join(suggestions)}" if suggestions else ""
    raise ValueError(f"Drug {query!r} not found in PrimeKG subgraph.{hint}")


class BiologicalPathExplainer:
    """Build lightweight adjacency maps from primekg_adr.pt and trace 2-hop / 3-hop paths."""

    def __init__(self, graph, id_maps):
        self.id_maps = id_maps

        self.drug_to_prot = defaultdict(list)
        self.prot_to_drug = defaultdict(list)
        ei = graph["drug", "drug_protein", "gene/protein"].edge_index
        for d, p in zip(ei[0].tolist(), ei[1].tolist()):
            self.drug_to_prot[d].append(p)
            self.prot_to_drug[p].append(d)

        self.drug_to_dis = defaultdict(list)
        self.dis_to_drug = defaultdict(list)
        for rel in ("indication", "contraindication", "off-label use"):
            ei = graph["drug", rel, "disease"].edge_index
            for d, dis in zip(ei[0].tolist(), ei[1].tolist()):
                self.drug_to_dis[d].append((dis, rel))
                self.dis_to_drug[dis].append((d, rel))

        self.prot_to_prot = defaultdict(list)
        ei = graph["gene/protein", "protein_protein", "gene/protein"].edge_index
        for p1, p2 in zip(ei[0].tolist(), ei[1].tolist()):
            self.prot_to_prot[p1].append(p2)
            self.prot_to_prot[p2].append(p1)

        self.prot_to_path = defaultdict(list)
        self.path_to_prot = defaultdict(list)
        ei = graph["pathway", "pathway_protein", "gene/protein"].edge_index
        for pw, p in zip(ei[0].tolist(), ei[1].tolist()):
            self.path_to_prot[pw].append(p)
            self.prot_to_path[p].append(pw)

        self.pheno_to_drugs = defaultdict(set)
        ei = graph["drug", "drug_effect", "effect/phenotype"].edge_index
        for d, ph in zip(ei[0].tolist(), ei[1].tolist()):
            self.pheno_to_drugs[ph].add(d)

    def _name(self, nt, idx):
        return self.id_maps[nt]["idx2name"][idx]

    def explain(self, drug_idx, pheno_idx, max_paths=3):
        paths = []
        seen = set()
        target_drugs = self.pheno_to_drugs.get(pheno_idx, set())
        if not target_drugs:
            return paths

        d_name = self._name("drug", drug_idx)
        ph_name = self._name("effect/phenotype", pheno_idx)

        def add_path(text):
            if text not in seen:
                seen.add(text)
                paths.append(text)
            return len(paths) >= max_paths

        sorted_prots = sorted(
            self.drug_to_prot.get(drug_idx, ()),
            key=lambda p: len(self.prot_to_drug.get(p, ())),
        )
        fallback_paths = []

        # 1. 3-hop shared protein: collect at most 1 path per unique protein (cap early to leave room for diverse hops)
        prot_pass_limit = min(max_paths, 2) if max_paths >= 2 else max_paths
        for p in sorted_prots:
            p_name = self._name("gene/protein", p)
            took_one_for_p = False
            for other_d in self.prot_to_drug.get(p, ()):
                if other_d != drug_idx and other_d in target_drugs:
                    candidate = (
                        f"{d_name} --[drug_protein]--> {p_name} <--[drug_protein]-- "
                        f"{self._name('drug', other_d)} --[drug_effect]--> {ph_name}"
                    )
                    if not took_one_for_p and len(paths) < prot_pass_limit:
                        took_one_for_p = True
                        if add_path(candidate):
                            return paths
                    else:
                        fallback_paths.append(candidate)

        # 2. 3-hop shared disease context: collect up to 1 diverse path before checking pathway/PPI
        dis_added = False
        for dis, rel1 in self.drug_to_dis.get(drug_idx, ()):
            dis_name = self._name("disease", dis)
            for other_d, rel2 in self.dis_to_drug.get(dis, ()):
                if other_d != drug_idx and other_d in target_drugs:
                    candidate = (
                        f"{d_name} --[{rel1}]--> {dis_name} <--[{rel2}]-- "
                        f"{self._name('drug', other_d)} --[drug_effect]--> {ph_name}"
                    )
                    if not dis_added:
                        dis_added = True
                        if add_path(candidate):
                            return paths
                    else:
                        fallback_paths.append(candidate)

        # 3. 4-hop Pathway-mediated: Drug -> Protein1 <- Pathway -> Protein2 <- Drug2 -> ADR
        for p1 in sorted_prots[:15]:
            p1_name = self._name("gene/protein", p1)
            for pw in self.prot_to_path.get(p1, ())[:10]:
                pw_name = self._name("pathway", pw)
                for p2 in self.path_to_prot.get(pw, ())[:25]:
                    if p2 == p1:
                        continue
                    p2_name = self._name("gene/protein", p2)
                    for other_d in self.prot_to_drug.get(p2, ()):
                        if other_d != drug_idx and other_d in target_drugs:
                            if add_path(
                                f"{d_name} --[drug_protein]--> {p1_name} <--[pathway]--> {pw_name} "
                                f"--[pathway]--> {p2_name} <--[drug_protein]-- "
                                f"{self._name('drug', other_d)} --[drug_effect]--> {ph_name}"
                            ):
                                return paths
                            break

        # 4. 4-hop PPI-mediated: Drug -> Protein1 --[PPI]--> Protein2 <- Drug2 -> ADR
        for p1 in sorted_prots[:15]:
            p1_name = self._name("gene/protein", p1)
            for p2 in self.prot_to_prot.get(p1, ())[:25]:
                p2_name = self._name("gene/protein", p2)
                for other_d in self.prot_to_drug.get(p2, ()):
                    if other_d != drug_idx and other_d in target_drugs:
                        if add_path(
                            f"{d_name} --[drug_protein]--> {p1_name} --[PPI]--> {p2_name} "
                            f"<--[drug_protein]-- {self._name('drug', other_d)} --[drug_effect]--> {ph_name}"
                        ):
                            return paths
                        break

        # 5. Backfill remaining slots from additional shared-protein / shared-disease paths
        for candidate in fallback_paths:
            if add_path(candidate):
                return paths

        return paths


@torch.inference_mode()
def predict_drug_adrs(cfg, drug_query, top_k=None, checkpoint_path=None, device_override=None, max_paths=None):
    top_k = int(top_k if top_k is not None else cfg["predict"]["top_k"])
    max_paths = int(max_paths if max_paths is not None else cfg["predict"]["max_paths_per_adr"])

    ckpt_path = resolve_path(checkpoint_path or cfg["paths"]["best_model_pt"])
    graph_pt = resolve_path(cfg["paths"]["graph_pt"])
    id_maps_json = resolve_path(cfg["paths"]["id_maps_json"])
    train_graph_pt = resolve_path(cfg["paths"]["splits_dir"]) / "train_graph.pt"

    for p in (ckpt_path, graph_pt, id_maps_json, train_graph_pt):
        if not p.is_file():
            raise FileNotFoundError(f"Required file missing: {p}")

    id_maps = load_json(id_maps_json)
    drug_idx, drug_id, drug_name = resolve_drug_query(drug_query, id_maps["drug"])

    full_graph = torch.load(graph_pt, map_location="cpu", weights_only=False)
    train_graph = torch.load(train_graph_pt, map_location="cpu", weights_only=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    device = resolve_device(device_override or cfg["train"]["device"])
    model = HeteroADRModel(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    edge_index_dict = {tuple(et): train_graph[et].edge_index.to(device) for et in train_graph.edge_types}
    z_dict = model.encode(edge_index_dict)

    drug_tensor = torch.tensor([drug_idx], dtype=torch.long, device=device)
    logits = model.score_all_phenotypes(z_dict, drug_tensor).squeeze(0)
    probs = torch.sigmoid(logits.float()).cpu()

    # Filter out all known ADRs of this drug in PrimeKG
    target_ei = full_graph["drug", "drug_effect", "effect/phenotype"].edge_index
    known_mask = target_ei[0] == drug_idx
    known_phenos = set(target_ei[1][known_mask].tolist())

    if known_phenos:
        probs[list(known_phenos)] = -1.0

    k = min(top_k, int((probs >= 0).sum().item()))
    top_scores, top_indices = torch.topk(probs, k=k)

    explainer = BiologicalPathExplainer(full_graph, id_maps)

    print(f"\n=== Novel ADR Predictions for: {drug_name} ({drug_id}, node_idx={drug_idx}) ===")
    print(f"Known PrimeKG ADRs filtered out: {len(known_phenos)} | Showing Top-{k} novel candidates:\n")

    results = []
    for rank, (p_idx_t, score_t) in enumerate(zip(top_indices, top_scores), start=1):
        p_idx = int(p_idx_t.item())
        prob = float(score_t.item())
        hpo_id = id_maps["effect/phenotype"]["idx2id"][p_idx]
        p_name = id_maps["effect/phenotype"]["idx2name"][p_idx]
        paths = explainer.explain(drug_idx, p_idx, max_paths=max_paths)
        print(f"#{rank:02d} | prob={prob:.4f} | {p_name} ({hpo_id})")
        if paths:
            for path_str in paths:
                print(f"      -> {path_str}")
        else:
            print("      -> (Latent GNN multi-hop neighborhood similarity; no direct 3/4-hop drug-shared path)")
        results.append({"rank": rank, "hpo_id": hpo_id, "name": p_name, "probability": prob, "paths": paths})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug", required=True, help="Drug name or DrugBank ID (e.g. Metformin or DB00331)")
    parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, help="Number of top novel ADRs to show (default from config: 10)")
    parser.add_argument("--checkpoint", type=Path, help="Path to best_model.pt")
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override device")
    parser.add_argument("--max-paths", type=int, help="Max biological explanation paths per predicted ADR")
    args = parser.parse_args()

    cfg = load_config(args.config)
    predict_drug_adrs(
        cfg,
        drug_query=args.drug,
        top_k=args.top_k,
        checkpoint_path=args.checkpoint,
        device_override=args.device,
        max_paths=args.max_paths,
    )


if __name__ == "__main__":
    main()
