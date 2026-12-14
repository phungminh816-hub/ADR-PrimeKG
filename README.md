# ADR_KG — Adverse Drug Reaction (ADR) Prediction on PrimeKG with Heterogeneous GNN

A biomedical knowledge-graph link prediction system for **Adverse Drug Reactions (`drug_effect`)** built on **PrimeKG**. It uses a **Heterogeneous Graph Neural Network (`HeteroConv` with `SAGEConv` or `GATv2Conv`)** paired with a **DistMult** decoder, optimized for 6 GB VRAM GPUs via FP16 mixed precision (AMP), and equipped with multi-hop biological path explanations and interactive data/evaluation visualization.

## Table of Contents

- [1. Overview](#1-overview)
- [2. Project Structure](#2-project-structure)
- [3. Virtual Environment Configuration (`.venv`)](#3-virtual-environment-configuration-venv)
  - [3.1 Prerequisites & Hardware](#31-prerequisites--hardware)
  - [3.2 Clone & Create Virtual Environment](#32-clone--create-virtual-environment)
  - [3.3 Install Dependencies](#33-install-dependencies)
  - [3.4 Verify Environment](#34-verify-environment)
- [4. Execution Architecture & Pipeline Flow](#4-execution-architecture--pipeline-flow)
  - [4.1 Step-by-Step Execution](#41-step-by-step-execution)
  - [4.2 End-to-End Pipeline (`pipeline`)](#42-end-to-end-pipeline-pipeline)
  - [4.3 Interactive Visualization Commands](#43-interactive-visualization-commands)
- [5. CLI Command & Flag Reference (`main.py`)](#5-cli-command--flag-reference-mainpy)
  - [5.1 Global Options](#51-global-options)
  - [5.2 Command Overview Table](#52-command-overview-table)
  - [5.3 Detailed Flag Specification by Command](#53-detailed-flag-specification-by-command)
  - [5.4 Standalone Module Execution (`python -m`)](#54-standalone-module-execution-python--m)
- [6. Configuration Reference (`configs/config.yaml`)](#6-configuration-reference-configsconfigyaml)
- [7. Benchmark Results](#7-benchmark-results)
- [8. Acknowledgements & License](#8-acknowledgements--license)

---

## 1. Overview

- **PrimeKG Biomedical Subgraph:** Streams raw `data/raw/kg.csv` and builds a clean heterogeneous graph with **5 node types** (`drug`, `effect/phenotype`, `gene/protein`, `disease`, `pathway`) and **7 relation types** (`drug_effect`, `drug_protein`, `indication`, `contraindication`, `off-label use`, `protein_protein`, `pathway_protein`).
- **Leak-Free Data Splitting:** Supports two **80% / 10% / 10%** Train/Val/Test split modes:
  - `random_edge`: Splits `drug_effect` edges randomly to predict missing ADRs for drugs present in the graph.
  - `drug_split`: Partitions drugs with zero overlap across Train / Val / Test to evaluate generalization to unseen drugs with no `drug_effect` training edges.
  - The message-passing graph (`data/splits/train_graph.pt`) strictly contains only training `drug_effect` (and `rev_drug_effect`) edges, enforced by automated leakage assertions and SHA-256 manifests.
- **Model & Training:**
  - `HeteroADRModel` encoder (`SAGEConv` or `GATv2Conv` with residual connections and `LayerNorm`) + `DistMult` link decoder.
  - Per-epoch dynamic negative sampling (`uniform` or degree-weighted `degree` with power `0.75` to mitigate popularity bias).
  - Supports `BCEWithLogitsLoss` (default) and `Asymmetric Loss (ASL)`.
  - `AdamW`, `ReduceLROnPlateau` / `CosineAnnealingLR`, FP16 AMP, chunked decoding (`decode_chunk_size: 65536`) for low peak VRAM, and Early Stopping on Validation PR-AUC (`1:5`).
- **Evaluation, Explainability & Interactive Plotting:**
  - Learns the optimal classification threshold ($\tau^*$, maximizing F1) on Validation; reports Test `ROC-AUC`, `PR-AUC`, `F1`, `Precision`, and `Recall` at fixed negative ratios (`1:1` and `1:5`), alongside full-catalog filtered link ranking (`MRR`, `Hits@10`, `Hits@50`).
  - Traces 3-hop and 4-hop biological explanation paths (shared protein target, shared disease context, pathway-mediated, and PPI-mediated) for Top-K novel predicted ADRs of any query drug.
  - **Interactive Visualization Only:** All charts in `data/plot_data.py` and `metric/plot_report.py` are rendered interactively in `matplotlib` windows via `plt.show()` — no PNG or image files are exported to disk.

---

## 2. Project Structure

All paths inside configs, manifests, checkpoints, and reports are resolved relative to the repository root (`ADR-PrimeKG/`), so the project runs out-of-the-box on any machine after cloning:

```text
ADR-PrimeKG/
├── main.py                              # Unified argparse CLI entrypoint for all stages & full pipeline
├── README.md                            # Complete setup guide, execution architecture & CLI reference
├── LICENSE                              # MIT License
├── requirements.txt                     # Python package dependencies
├── .gitignore                           # Excludes .venv, large binaries (*.csv, *.pt, *.npz), and run folders
├── .venv/                               # Local Python 3.12 virtual environment (created during setup)
├── configs/
│   └── config.yaml                      # Central configuration (relative paths, hyperparameters, seed=42)
├── data/                                # Data artifacts + download, graph build, split & raw/filtered analysis
│   ├── __init__.py
│   ├── download.py                      # Download PrimeKG via PyTDC & write SHA-256 manifest
│   ├── build_graph.py                   # Filter 5 node types / 7 relations & package PyG HeteroData
│   ├── split_edges.py                   # Leak-free Train/Val/Test split + fixed 1:1 & 1:5 negatives
│   ├── analyze.py                       # SHA-256 verification, raw & filtered stats + comparison
│   ├── plot_data.py                     # 3-stage interactive plots: Raw PrimeKG, Filtered Subgraph & Comparison
│   ├── raw/                             # Raw kg.csv (downloaded), source.json, cached raw_stats.json
│   ├── processed/                       # primekg_adr.pt, id_maps.json, graph_stats.json
│   └── splits/                          # train_graph.pt, splits.pt, split_meta.json
├── train/                               # Model, sampler, losses, training loop, inference & checkpoints
│   ├── __init__.py
│   ├── utils.py                         # Config loading, relative/resolve path helpers, seeding, SHA-256, run tracking
│   ├── model.py                         # HeteroADRModel (SAGEConv / GATv2Conv + DistMult)
│   ├── sampler.py                       # DynamicNegativeSampler (uniform / degree)
│   ├── losses.py                        # BCEWithLogitsLoss & AsymmetricLoss (ASL)
│   ├── train.py                         # FP16 AMP training loop, Early Stopping & run snapshotting
│   ├── predict.py                       # Top-K novel ADR prediction & biological path explainer
│   └── checkpoints/
│       └── best_model.pt                # Active best-performing model checkpoint
└── metric/                              # Evaluation, interactive plotting & run tracking (2 flat subfolders)
    ├── __init__.py
    ├── evaluate.py                      # Test evaluation (tau*, ROC-AUC, PR-AUC, F1, MRR, Hits@K)
    ├── plot_report.py                   # Interactive Learning Curves, ROC/PR, Score Distribution & Run Comparison
    ├── latest/                          # Latest run metrics (train_history.csv, test_metrics.json, test_predictions.npz)
    └── runs/                            # Timestamped snapshots (<tag>_<UTC>_seed<seed>/ with config, metadata, summary, checkpoint, metrics)
```

---

## 3. Virtual Environment Configuration (`.venv`)

### 3.1 Prerequisites & Hardware

- **Python:** `3.12` (recommended; matches PyTorch CUDA 12.6 wheels and project dependency constraints).
- **Hardware:** NVIDIA GPU with CUDA 12.6 support and 6 GB+ VRAM (e.g., RTX A1000 6 GB; peak VRAM is ~0.75 GB for `SAGEConv` and ~2.9 GB for `GATv2Conv`), or CPU fallback via `--device cpu`.
- **Disk Space:** ~3 GB free for `.venv` (with PyTorch CUDA) + ~1 GB for `data/raw/kg.csv` and generated `.pt` graph tensors.
- **Interactive Display:** A GUI backend for `matplotlib` (Windows desktop, macOS, or X11/Wayland on Linux) to view interactive plots; in headless environments, set `MPLBACKEND=Agg`.

### 3.2 Clone & Create Virtual Environment

Run from your terminal inside the cloned repository root (`ADR-PrimeKG/`):

**Windows (PowerShell):**

```powershell
git clone https://github.com/phungminh816-hub/ADR-PrimeKG.git
cd ADR-PrimeKG
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS (Bash):**

```bash
git clone https://github.com/phungminh816-hub/ADR-PrimeKG.git
cd ADR-PrimeKG
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3.3 Install Dependencies

1. Upgrade `pip` and install PyTorch (choose **GPU CUDA 12.6** or **CPU-only**):

```powershell
python -m pip install --upgrade pip

# Option A — NVIDIA GPU (CUDA 12.6):
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126

# Option B — CPU-only machine:
# python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

2. Install all core dependencies from `requirements.txt` and then install `PyTDC`:

```powershell
python -m pip install -r requirements.txt
python -m pip install PyTDC==0.4.1 --no-deps
```

> **Why `--no-deps` for `PyTDC==0.4.1`?** `PyTDC==0.4.1` declares `rdkit-pypi`, which does not publish Python 3.12 wheels. All runtime packages required by `tdc.resource.PrimeKG` (`requests`, `huggingface-hub`, `fuzzywuzzy`, `pandas`, `numpy`, `scikit-learn`, `tqdm`) are already declared in `requirements.txt` and installed cleanly beforehand.

**Core Packages Installed in `.venv`:**

| Package | Requirement (`requirements.txt`) | Role |
| :--- | :--- | :--- |
| `torch` | `>=2.4` (`cu126` or `cpu`) | Tensor engine, FP16 AMP, GPU training |
| `torch-geometric` | `>=2.5` | `HeteroData`, `HeteroConv`, `SAGEConv`, `GATv2Conv` |
| `PyTDC` | `==0.4.1` (`--no-deps`) | PrimeKG dataset downloader (`tdc.resource.PrimeKG`) |
| `pandas`, `numpy`, `scikit-learn` | `>=2.0`, `>=1.26`, `>=1.4` | Streaming CSV processing, ROC-AUC / PR-AUC / F1 |
| `pyyaml`, `tqdm` | `>=6.0`, `>=4.66` | Config loading and progress bars |
| `requests`, `huggingface-hub`, `fuzzywuzzy` | `>=2.31`, `>=0.24`, `>=0.18` | `PyTDC` runtime HTTP/data fetching |
| `matplotlib`, `seaborn` | `>=3.8`, `>=0.13` | Interactive data & evaluation plotting |

### 3.4 Verify Environment

```powershell
python -c "import torch, torch_geometric, pandas, numpy, sklearn, yaml, tqdm, matplotlib, seaborn; from tdc.resource import PrimeKG; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

*(You can also run any command without activating `.venv` by invoking `.\.venv\Scripts\python.exe main.py ...` on Windows or `./.venv/bin/python main.py ...` on Linux/macOS.)*

---

## 4. Execution Architecture & Pipeline Flow

```text
[1] download       --> data/raw/kg.csv + data/raw/source.json (SHA-256)
[2] analyze        --> data/raw/raw_stats.json + 3-stage charts (Raw -> Filtered -> Comparison)
[3] build-graph    --> data/processed/primekg_adr.pt + id_maps.json + graph_stats.json
[4] split          --> data/splits/train_graph.pt + splits.pt + split_meta.json (SHA-256)
[5] train          --> train/checkpoints/best_model.pt + metric/latest/train_history.csv
                       + metric/runs/<encoder>_<split>_<loss>_<UTC>_seed<seed>/
[6] evaluate       --> metric/latest/test_metrics.json + test_predictions.npz (+ mirrored in run dir)
[7] plot / runs    --> interactive charts (Learning Curves, ROC/PR, Score Distribution, Comparison)
[8] predict        --> Top-K novel ADRs + 3-hop / 4-hop biological explanation paths
```

### 4.1 Step-by-Step Execution

```powershell
# Step 1: Download PrimeKG and verify SHA-256 integrity
python main.py download
python main.py analyze --verify-checksums

# Step 2: Build the HeteroData subgraph (5 node types, 7 relations) and inspect 3-stage data plots
python main.py build-graph
python main.py analyze --verify-checksums --plot

# Step 3: Create leak-free 80/10/10 splits (random_edge or drug_split)
python main.py split --mode random_edge

# Step 4: Train on GPU with FP16 AMP
python main.py train

# Step 5: Evaluate on Test and inspect evaluation figures interactively
python main.py evaluate
python main.py plot

# Step 6: List timestamped runs and predict novel ADRs for a drug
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

### 4.3 Interactive Visualization Commands

All plots open interactively via `matplotlib` (`plt.show()`); close each figure window to advance to the next one:

```powershell
# Data analysis (opens 3 interactive windows in sequence):
#   Window 1: Stage 1 — Raw PrimeKG (all 10 node types & all 30 relations)
#   Window 2: Stage 2 — Filtered Subgraph (5 node types, 7 relations, ADR degree skew)
#   Window 3: Stage 3 — Raw vs Filtered Comparison (node retention, relation dedup, funnel)
python main.py analyze --plot

# Evaluation plots for latest run (opens 3 interactive windows: Learning Curves, ROC/PR, Score Distribution)
python main.py plot

# Evaluation plots for a specific run snapshot in metric/runs/
python main.py plot --run sage_random_edge_bce_20261205T081711_822153Z_seed42

# Multi-run benchmark comparison across evaluated runs (6 metrics: ROC-AUC, PR-AUC, F1, MRR, Hits@10, Hits@50)
python main.py plot --compare <run_id_1> <run_id_2>
```

---

## 5. CLI Command & Flag Reference (`main.py`)

### 5.1 Global Options

Global flags work either **before** or **after** `<command>`:

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--config PATH` | `Path` | `configs/config.yaml` | Override path to YAML configuration file |
| `-h`, `--help` | flag | — | Show help for `main.py` or any subcommand (`python main.py <command> --help`) |

### 5.2 Command Overview Table

| # | Command | Purpose | Key Flags |
| :---: | :--- | :--- | :--- |
| 1 | `download` | Download `kg.csv` via PyTDC and write SHA-256 manifest | `--force`, `--config` |
| 2 | `analyze` | Verify checksums, compute raw & filtered stats, and show 3-stage charts | `--verify-checksums`, `--skip-raw`, `--rescan-raw`, `--output`, `--plot`, `--config` |
| 3 | `build-graph` | Filter PrimeKG subgraph and build `HeteroData` | `--config` |
| 4 | `split` | Create leak-free 80/10/10 splits and fixed 1:1 & 1:5 negative pairs | `--mode`, `--seed`, `--config` |
| 5 | `train` | Train `HeteroADRModel`, save checkpoint, and stamp `metric/runs/` | `--encoder`, `--loss`, `--sampler`, `--epochs`, `--lr`, `--no-amp`, `--device`, `--config` |
| 6 | `evaluate` | Evaluate checkpoint on Test (`ROC-AUC`, `PR-AUC`, `F1`, `MRR`, `Hits@K`) | `--checkpoint`, `--run`, `--device`, `--config` |
| 7 | `plot` | Display learning curves, ROC/PR, score distribution, or run comparison | `--run`, `--compare`, `--config` |
| 8 | `predict` | Predict Top-K novel ADRs for a drug with biological explanation paths | `--drug`, `--top-k` / `--top_k`, `--checkpoint`, `--device`, `--max-paths`, `--config` |
| 9 | `runs` | List summary table of all timestamped runs in `metric/runs/` | `--config` |
| 10 | `pipeline` | Run `download -> build-graph -> split -> train -> evaluate -> plot` | `--skip-download`, `--skip-build`, `--skip-split`, `--skip-plot`, `--force-download`, plus `split` & `train` flags |

### 5.3 Detailed Flag Specification by Command

1. **`download`**:
   - `--force`: Re-download `data/raw/kg.csv` and overwrite `source.json` even if already present.
   - Example: `python main.py download --force`
2. **`analyze`**:
   - `--verify-checksums`: Compute SHA-256 of `data/raw/kg.csv` and check against `data/raw/source.json`.
   - `--skip-raw`: Skip raw `kg.csv` analysis when `data/processed/graph_stats.json` already exists (shows Stage 2 only).
   - `--rescan-raw`: Force streaming re-scan of `data/raw/kg.csv` instead of reading cached `data/raw/raw_stats.json`.
   - `--output PATH`: Write full JSON report (source, processed, raw, comparison) to `PATH` instead of stdout.
   - `--plot`: Display interactive 3-stage PrimeKG charts (`plot_raw_primekg`, `plot_kg_balance`, `plot_raw_vs_filtered`).
   - Example: `python main.py analyze --verify-checksums --plot`
3. **`build-graph`**:
   - Uses `configs/config.yaml` (`graph.allowed_node_types` and `graph.allowed_relations`) to produce `primekg_adr.pt`, `id_maps.json`, and `graph_stats.json`.
   - Example: `python main.py build-graph`
4. **`split`**:
   - `--mode {random_edge,drug_split}`: Override `split.mode` (`random_edge` or zero-drug-overlap `drug_split`).
   - `--seed INT`: Override `seed` (default: `42`).
   - Example: `python main.py split --mode drug_split --seed 42`
5. **`train`**:
   - `--encoder {sage,gatv2}`: Override `model.encoder_type` (`sage` default or `gatv2`).
   - `--loss {bce,asl}`: Override `loss.type` (`bce` default or Asymmetric Loss `asl`).
   - `--sampler {uniform,degree}`: Override `sampler.mode` (`degree` default or `uniform`).
   - `--epochs INT`: Override `train.epochs` (default: `100`).
   - `--lr FLOAT`: Override `train.lr` (default: `0.001`).
   - `--no-amp`: Disable FP16 mixed precision (`train.use_amp = False`).
   - `--device {auto,cuda,cpu}`: Override `train.device` (default: `auto`).
   - Example: `python main.py train --encoder gatv2 --loss asl --epochs 80`
6. **`evaluate`**:
   - `--checkpoint PATH`: Path to `best_model.pt` (default: `train/checkpoints/best_model.pt`).
   - `--run RUN_OR_DIR`: Run ID or directory inside `metric/runs/` (automatically loads `<run>/best_model.pt` and mirrors outputs there).
   - `--device {auto,cuda,cpu}`: Override `train.device`.
   - Example: `python main.py evaluate --run sage_random_edge_bce_20261205T081711_822153Z_seed42`
7. **`plot`**:
   - `--run RUN_OR_DIR`: Plot Learning Curves, ROC/PR, and Score Distribution for a specific run in `metric/runs/` (defaults to `metric/latest/`).
   - `--compare RUN1 RUN2 ...`: Compare two or more evaluated runs side-by-side in an interactive bar chart.
   - Example: `python main.py plot --compare run_a run_b`
8. **`predict`**:
   - `--drug STR` *(required)*: Drug name or DrugBank ID (e.g., `"Metformin"` or `"DB00331"`).
   - `--top-k INT` / `--top_k INT`: Number of top novel ADRs to display (default: `10`).
   - `--checkpoint PATH`: Path to `best_model.pt` (default: `train/checkpoints/best_model.pt`).
   - `--device {auto,cuda,cpu}`: Override `train.device`.
   - `--max-paths INT`: Maximum biological explanation paths shown per ADR (default: `3`).
   - Example: `python main.py predict --drug "DB00331" --top-k 10 --max-paths 3`
9. **`runs`**:
   - Prints a formatted table of all run snapshots under `metric/runs/` (`Run ID`, `Status`, `Encoder`, `Split`, `Loss`, `Best Ep`, `Val AP(1:5)`, `Test AUC`, `Test AP`, `Test F1`, `MRR`, `Hits@10`).
   - Example: `python main.py runs`
10. **`pipeline`**:
    - `--skip-download`, `--skip-build`, `--skip-split`, `--skip-plot`: Skip individual stages when artifacts already exist.
    - `--force-download`: Force re-download of `data/raw/kg.csv`.
    - Also accepts all `split` (`--mode`, `--seed`) and `train` (`--encoder`, `--loss`, `--sampler`, `--epochs`, `--lr`, `--no-amp`, `--device`) flags.
    - Example: `python main.py pipeline --skip-download --skip-build --encoder sage --epochs 50`

### 5.4 Standalone Module Execution (`python -m`)

Each module can also be invoked directly as a Python module:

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

## 6. Configuration Reference (`configs/config.yaml`)

All defaults live in `configs/config.yaml` using portable relative paths:

| Section | Key Parameters & Defaults |
| :--- | :--- |
| `seed` | `42` |
| `paths` | `raw_dir: data/raw`, `processed_dir: data/processed`, `splits_dir: data/splits`, `checkpoints_dir: train/checkpoints`, `best_model_pt: train/checkpoints/best_model.pt`, `runs_dir: metric/runs`, `latest_dir: metric/latest` |
| `graph` | `target_relation: ["drug", "drug_effect", "effect/phenotype"]`; 5 `allowed_node_types`; 7 `allowed_relations` |
| `split` | `mode: random_edge`, `train_ratio: 0.8`, `val_ratio: 0.1`, `test_ratio: 0.1`, `eval_neg_ratios: [1, 5]` |
| `model` | `encoder_type: sage`, `hidden_dim: 128`, `num_layers: 2`, `dropout: 0.3`, `gat_heads: 4`, `use_residual: true` |
| `sampler` | `neg_ratio: 5`, `mode: degree`, `degree_power: 0.75` |
| `loss` | `type: bce` (`asl_gamma_pos: 1.0`, `asl_gamma_neg: 4.0`, `asl_clip: 0.05` when `asl`) |
| `train` | `epochs: 100`, `patience: 15`, `lr: 0.001`, `weight_decay: 0.0001`, `grad_clip: 1.0`, `scheduler: plateau`, `val_neg_ratio_for_es: 5`, `use_amp: true`, `device: auto`, `decode_chunk_size: 65536` |
| `eval` | `threshold_method: pr_curve_f1_max`, `ranking_ks: [10, 50]`, `ranking_chunk_size: 256` |
| `predict` | `top_k: 10`, `max_paths_per_adr: 3` |

---

## 7. Benchmark Results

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

## 8. Acknowledgements & License

- **PrimeKG:** Chandak, P., Huang, K., & Zitnik, M. *Building a knowledge graph to enable precision medicine.* Scientific Data 10, 67 (2023).
- **PyTDC:** Huang, K., et al. *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS Datasets and Benchmarks (2021).
- **License:** Released under the [MIT License](LICENSE).
