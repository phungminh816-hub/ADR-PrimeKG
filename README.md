# ADR_KG — Adverse Drug Reaction (ADR) Prediction on PrimeKG with Heterogeneous GNN

A biomedical knowledge-graph link prediction system for **Adverse Drug Reactions (`drug_effect`)** built on **PrimeKG**. It uses a **Heterogeneous Graph Neural Network (`HeteroConv` with `SAGEConv` or `GATv2Conv`)** paired with a **DistMult** decoder, optimized for 6GB VRAM GPUs via FP16 mixed precision (AMP) and equipped with multi-hop biological path explanations.

## Table of Contents

- [1. Overview](#1-overview)
- [2. Project Structure](#2-project-structure)
- [3. Environment Setup (`.venv` — Python 3.12 + CUDA 12.6)](#3-environment-setup-venv--python-312--cuda-126)
- [4. Standard Workflow](#4-standard-workflow)
  - [4.1 Step-by-Step Execution](#41-step-by-step-execution)
  - [4.2 End-to-End Pipeline (`pipeline`)](#42-end-to-end-pipeline-pipeline)
- [5. CLI Command & Flag Reference (`main.py`)](#5-cli-command--flag-reference-mainpy)
  - [5.1 Unified CLI (`main.py`)](#51-unified-cli-mainpy)
  - [5.2 Standalone Module Execution](#52-standalone-module-execution)
- [6. Benchmark Results](#6-benchmark-results)
- [7. Acknowledgements & License](#7-acknowledgements--license)

---

## 1. Overview

- **PrimeKG Biomedical Subgraph:** Filters raw `kg.csv` into a clean heterogeneous graph with **5 node types** (`drug`, `effect/phenotype`, `gene/protein`, `disease`, `pathway`) and **7 relation types** (`drug_effect`, `drug_protein`, `indication`, `contraindication`, `off-label use`, `protein_protein`, `pathway_protein`).
- **Leak-Free Data Splitting:** Supports two **80% / 10% / 10%** Train/Val/Test split modes:
  - `random_edge`: Splits `drug_effect` edges randomly to predict missing ADRs for drugs present in the graph.
  - `drug_split`: Partitions drugs with zero overlap across Train / Val / Test to evaluate generalization to unseen drugs with no `drug_effect` training edges.
  - The message-passing graph (`train_graph.pt`) strictly contains only training `drug_effect` (and `rev_drug_effect`) edges, enforced by automated leakage assertions and SHA-256 manifests.
- **Model & Training:**
  - `HeteroADRModel` encoder (`SAGEConv` or `GATv2Conv` with residual connections and `LayerNorm`) + `DistMult` link decoder.
  - Per-epoch dynamic negative sampling (`uniform` or degree-weighted `degree` with power `0.75` to mitigate popularity bias).
  - Supports `BCEWithLogitsLoss` (default) and `Asymmetric Loss (ASL)`.
  - `AdamW`, `ReduceLROnPlateau` / `CosineAnnealingLR`, FP16 AMP, chunked decoding for low peak VRAM, and Early Stopping on Validation PR-AUC (`1:5`).
- **Evaluation & Explainability:**
  - Learns the optimal classification threshold ($\tau^*$, maximizing F1) on Validation; reports Test `ROC-AUC`, `PR-AUC`, `F1`, `Precision`, and `Recall` at fixed negative ratios (`1:1` and `1:5`), alongside full-catalog filtered link ranking (`MRR`, `Hits@10`, `Hits@50`).
  - Traces 3-hop and 4-hop biological explanation paths (shared protein target, shared disease context, pathway-mediated, and PPI-mediated) for Top-K novel predicted ADRs of any query drug.

---

## 2. Project Structure

The repository is organized into three focused packages (`data/`, `train/`, `metric/`) coordinated through a single root CLI (`main.py`):

```text
ADR-PrimeKG/
├── main.py                              # Unified argparse CLI entrypoint for all stages & full pipeline
├── README.md                            # Project documentation, setup guide, workflow & CLI reference
├── LICENSE                              # MIT License
├── requirements.txt                     # Python package dependencies
├── .venv/                               # Python 3.12 virtual environment (PyTorch CUDA 12.6)
├── configs/
│   └── config.yaml                      # Central configuration (paths, hyperparameters, seed=42)
├── data/                                # Data artifacts + download, subgraph filtering, splitting & analysis
│   ├── __init__.py
│   ├── download.py                      # Download PrimeKG via PyTDC + write SHA-256 manifest
│   ├── build_graph.py                   # Filter 5 node types / 7 relations & package PyG HeteroData
│   ├── split_edges.py                   # Leak-free Train/Val/Test split + fixed 1:1 & 1:5 negatives
│   ├── analyze.py                       # SHA-256 verification, raw-vs-filtered stats & plot trigger
│   ├── plot_data.py                     # 3-stage interactive plots: Raw PrimeKG, Filtered Subgraph & Comparison
│   ├── raw/                             # Raw dataset files (kg.csv, source.json, raw_stats.json)
│   ├── processed/                       # Processed graph artifacts (primekg_adr.pt, id_maps.json, graph_stats.json)
│   └── splits/                          # Leak-free split artifacts (train_graph.pt, splits.pt, split_meta.json)
├── train/                               # Core ML source code, training loop, inference & checkpoints
│   ├── __init__.py
│   ├── utils.py                         # Config loading, seeding, SHA-256, atomic JSON & run tracking
│   ├── model.py                         # HeteroADRModel (SAGEConv / GATv2Conv + DistMult)
│   ├── sampler.py                       # DynamicNegativeSampler (uniform / degree)
│   ├── losses.py                        # BCEWithLogitsLoss & AsymmetricLoss (ASL)
│   ├── train.py                         # FP16 AMP training loop, Early Stopping & run snapshotting
│   ├── predict.py                       # Top-K novel ADR prediction & biological path explainer
│   └── checkpoints/
│       └── best_model.pt                # Active best-performing model checkpoint
└── metric/                              # Evaluation, plotting & timestamped run tracking (2 flat subfolders)
    ├── __init__.py
    ├── evaluate.py                      # Test evaluation (tau*, ROC-AUC, PR-AUC, F1, MRR, Hits@K)
    ├── plot_report.py                   # Learning curves, ROC/PR, score distributions & multi-run comparison
    ├── latest/                          # Latest run artifacts (train_history.csv, test_metrics.json, test_predictions.npz)
    └── runs/                            # Timestamped snapshots (<tag>_<UTC>_seed<seed>/ with config, metadata, summary, checkpoint, metrics)
```

---

## 3. Environment Setup (`.venv` — Python 3.12 + CUDA 12.6)

Run the following commands from the repository root (`ADR-PrimeKG/`):

**Windows (PowerShell):**

```powershell
# 1. Create and activate the .venv virtual environment (Python 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install PyTorch with CUDA 12.6
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3. Install core project dependencies and PyTDC
python -m pip install -r requirements.txt
python -m pip install PyTDC==0.4.1 --no-deps
```

**Linux / macOS (Bash):**

```bash
# 1. Create and activate the .venv virtual environment (Python 3.12)
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Upgrade pip and install PyTorch (CUDA 12.6 or CPU build as applicable)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3. Install core project dependencies and PyTDC
python -m pip install -r requirements.txt
python -m pip install PyTDC==0.4.1 --no-deps
```

> **Why `--no-deps` for `PyTDC==0.4.1`?** `PyTDC==0.4.1` pins `rdkit-pypi`, which does not publish Python 3.12 wheels; its required runtime packages (`requests`, `huggingface-hub`, `fuzzywuzzy`, `pandas`, `numpy`, `scikit-learn`, `tqdm`) are already installed via `requirements.txt`.

Verify GPU and library installation:

```powershell
python -c "import torch, torch_geometric; from tdc.resource import PrimeKG; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

*(You can also run any command without activating the environment via `.\.venv\Scripts\python.exe main.py ...` on Windows or `./.venv/bin/python main.py ...` on Linux/macOS.)*

---

## 4. Standard Workflow

### 4.1 Step-by-Step Execution

```powershell
# Step 1: Download PrimeKG and verify SHA-256 integrity
python main.py download
python main.py analyze --verify-checksums

# Step 2: Build the HeteroData subgraph (5 node types, 7 relations) and analyze Raw vs Filtered PrimeKG
python main.py build-graph
python main.py analyze --verify-checksums --plot

# Step 3: Create leak-free 80/10/10 splits (random_edge or drug_split)
python main.py split --mode random_edge

# Step 4: Train on GPU with FP16 AMP
python main.py train

# Step 5: Evaluate on Test and display result figures interactively
python main.py evaluate
python main.py plot

# Step 6: Inspect timestamped runs and predict novel ADRs for a drug
python main.py runs
python main.py predict --drug "Metformin" --top-k 10
```

### 4.2 End-to-End Pipeline (`pipeline`)

```powershell
# Run all stages sequentially: download -> build-graph -> split -> train -> evaluate -> plot
python main.py pipeline

# Skip already-prepared data stages to benchmark a new model configuration
python main.py pipeline --skip-download --skip-build --skip-split --encoder gatv2 --loss asl --epochs 50
```

---

## 5. CLI Command & Flag Reference (`main.py`)

### 5.1 Unified CLI (`main.py`)

Global options (accepted either before or after `<command>`):
- `--config PATH`: Path to a custom YAML configuration file (default: `configs/config.yaml`).
- `-h`, `--help`: Show help for `main.py` or any subcommand (`python main.py <command> --help`).

| Command | Description | Supported Flags | Example |
| :--- | :--- | :--- | :--- |
| `download` | Download `data/raw/kg.csv` via PyTDC and write SHA-256 provenance to `data/raw/source.json` | `--force`, `--config` | `python main.py download --force` |
| `analyze` | Verify checksums, compute raw & filtered PrimeKG stats, and display 3-stage charts (Raw, Filtered, Comparison) | `--verify-checksums`, `--skip-raw`, `--rescan-raw`, `--output PATH`, `--plot`, `--config` | `python main.py analyze --verify-checksums --plot` |
| `build-graph` | Filter PrimeKG subgraph and save `primekg_adr.pt`, `id_maps.json`, `graph_stats.json` | `--config` | `python main.py build-graph` |
| `split` | Create leak-free 80/10/10 splits and fixed 1:1 & 1:5 negative pairs | `--mode {random_edge,drug_split}`, `--seed INT`, `--config` | `python main.py split --mode drug_split --seed 42` |
| `train` | Train `HeteroADRModel`, save checkpoint, and create a timestamped snapshot in `metric/runs/` | `--encoder {sage,gatv2}`, `--loss {bce,asl}`, `--sampler {uniform,degree}`, `--epochs INT`, `--lr FLOAT`, `--no-amp`, `--device {auto,cuda,cpu}`, `--config` | `python main.py train --encoder gatv2 --loss asl --epochs 80` |
| `evaluate` | Evaluate on Test (`ROC-AUC`, `PR-AUC`, `F1` at Val $\tau^*$, `MRR`, `Hits@10/50`) | `--checkpoint PATH`, `--run RUN_OR_DIR`, `--device {auto,cuda,cpu}`, `--config` | `python main.py evaluate --run sage_random_edge_bce_20261205T081711_822153Z_seed42` |
| `plot` | Display learning curves, ROC/PR curves, score distributions, or multi-run benchmark comparisons | `--run RUN_OR_DIR`, `--compare RUN1 RUN2 ...`, `--config` | `python main.py plot --compare run_a run_b` |
| `predict` | Predict Top-K novel ADRs for a drug with 3-hop / 4-hop biological explanation paths | `--drug STR` *(required)*, `--top-k INT` (or `--top_k`), `--checkpoint PATH`, `--device {auto,cuda,cpu}`, `--max-paths INT`, `--config` | `python main.py predict --drug "DB00331" --top-k 10 --max-paths 3` |
| `runs` | Display a summary table of all timestamped runs stored in `metric/runs/` | `--config` | `python main.py runs` |
| `pipeline` | Run `download -> build-graph -> split -> train -> evaluate -> plot` end-to-end | `--skip-download`, `--skip-build`, `--skip-split`, `--skip-plot`, `--force-download`, plus all `split` and `train` flags | `python main.py pipeline --skip-download --skip-build` |

### 5.2 Standalone Module Execution

Each package module can also be executed standalone via `python -m`:

```powershell
python -m data.download
python -m data.analyze --verify-checksums --plot
python -m data.build_graph
python -m data.split_edges
python -m train.train
python -m train.predict --drug "Metformin" --top-k 10
python -m metric.evaluate
python -m metric.plot_report
```

---

## 6. Benchmark Results

Baseline test performance on the PrimeKG ADR subgraph (**30,822** nodes, **496,604** edges, **64,784** `drug_effect` positive pairs across **6,681** drugs and **990** phenotypes) using `SAGEConv` + `DistMult` + `BCEWithLogitsLoss` + degree-weighted negative sampling (`random_edge` 80/10/10 split, `seed=42`, Best Epoch `27`):

| Evaluation Setting | Optimal Val $\tau^*$ | Test ROC-AUC | Test PR-AUC | Test F1 | Test Precision | Test Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed Negatives `1:1` (`6,479` pos / `6,479` neg) | `0.1007` | `0.9065` | `0.9098` | `0.8302` | `0.8234` | `0.8372` |
| Fixed Negatives `1:5` (`6,479` pos / `32,395` neg) | `0.1473` | `0.9049` | `0.7252` | `0.6747` | `0.6711` | `0.6783` |

**Filtered Full-Catalog Link Ranking** (`6,479` test queries across `990` phenotypes):
- **MRR:** `0.2157`
- **Hits@10:** `0.3829`
- **Hits@50:** `0.6592`

---

## 7. Acknowledgements & License

- **PrimeKG:** Chandak, P., Huang, K., & Zitnik, M. *Building a knowledge graph to enable precision medicine.* Scientific Data 10, 67 (2023).
- **PyTDC:** Huang, K., et al. *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS Datasets and Benchmarks (2021).
- **License:** Released under the [MIT License](LICENSE).
