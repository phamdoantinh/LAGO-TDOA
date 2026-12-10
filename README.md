<div align="center">

# LAGO-TDoA

**Learning-Assisted Geometric Optimization with Online Calibration**

Indoor UWB TDoA localization on **RACKS** (train + validation, 13,076 packets) and **RACKS2** (test, 6,888 packets), built as a four-stage sequential pipeline with three **Block 1 (prior network)** variants (`lago`, `sia`, `sia_cnnae`) sharing Blocks 2–4, datasets, folds, and validation views (`S`, `D`, `O`).

[![Python 3](https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white)](#installing-and-running-the-main-pipeline-lago_pkg)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-RACKS%20%7C%20RACKS2-0A7E8C?style=flat-square)](#input-datasets-from-lagopy-prepare)
[![Variants](https://img.shields.io/badge/Variants-lago%20%7C%20sia%20%7C%20sia__cnnae-4B5563?style=flat-square)](#pipeline-and-three-variants)
[![Experiments](https://img.shields.io/badge/Experiments-13%20Modules-2E7D32?style=flat-square)](#running-all-or-individual-experiments-experiments)

[Pipeline and Variants](#pipeline-and-three-variants) · [Repository Structure](#repository-structure) · [Usage and Quickstart](#usage-and-quickstart) · [Experiments](#running-all-or-individual-experiments-experiments) · [Results and Figures](#preliminary-results-and-figures)

</div>

---

## Pipeline and Three Variants

The system consists of four sequential blocks following preprocessing. The three variants (`lago`, `sia`, `sia_cnnae`) differ only in **Block 1 (prior network)** while sharing Blocks 2–4, data splits, folds, and validation views (`S`, `D`, `O`).

### Pipeline Overview

| Block | Function | Trained? |
|---|---|---|
| Preprocessing | Raw packets → structured packets (15 shared anchors), classic TDoA, labels from `gt.csv` | No |
| 1. Prior network | CIR + `p_TDoA` → prior estimate `mu` (correcting `p_TDoA`) | Yes (P1: anchor dropout + random offsets) |
| 2. Link network | Per-link CIR + sync status + received power → bias `b` and uncertainty `sigma` | Yes |
| 3. Window solver | Damped Gauss-Newton over the latest `K = 32` packets, constant velocity, Huber `0.25`, prior `kappa = 0.1` | No |
| 4. Calibration | Online per-anchor offset self-calibration without ground truth, updated every 32 packets | No |

### Block 1 Variants

| Variant | CIR Encoder | Encoder Layers | Temporal Module | Inference Mode | Output Directory |
|---|---|---|---|---|---|
| `lago` | Linear `150→64` | 4 | Causal Transformer (window 16) | window 16 | `runs/` |
| `sia` | Linear `150→64` | 4 | SIA-LSTM (decaying with `dt`) | `stream` / `window` | `runs_sia/` |
| `sia_cnnae` | 1D-CNN autoencoder | 1 | SIA-LSTM | `stream` / `window` | `runs_sia_cnnae/` |

---

## Repository Structure

```text
LAGO-TDOA/
├── lago.py                            # Main CLI: prepare | run | inspect | plot | compare
├── run_all.sh                         # End-to-end runner: prepare -> 3 variants -> plot -> compare
├── requirements.txt
├── lago_pkg/                          # Core library (data, models, training, fusion, evaluation)
│   ├── config.py                      # ENC / PRIOR / Q / LAGO constants, VARIANTS, apply_variant
│   ├── paths.py                       # P.out / P.cache paths, log()
│   ├── cli.py                         # CLI command routing
│   ├── data/                          # raw, tdoa, prepare, cache, splits, views
│   ├── models/                        # prior (3 variants), cir_encoder, sia_lstm, link, common
│   ├── training/                      # prior_windowed, prior_streaming, train_prior, train_link, pipeline
│   ├── fusion/                        # solver (Block 3), fuser (Blocks 3 + 4)
│   ├── evaluation/                    # metrics, report, plots, compare
│   └── commands/                      # run, inspect_packet
├── baselines/                         # Reference paper reproductions (sharing cache/)
│   └── coppens2026/                   # Coppens et al. (IEEE TWC 2026, Config 9)
│       ├── model.py                   # TDoACorrector (per-CIR, fixed order, spatial PE)
│       ├── train.py                   # Standalone (30 s blocked val) & 5-fold / Aug9 / Aug17 training
│       └── reference.py               # Published metrics from the paper
├── experiments/                       # Reviewer & ablation experiment suite (organized by topic)
│   ├── PROTOCOL.md                    # Evaluation protocol & module catalog
│   ├── runner.py                      # Orchestrator to run all or selected experiments (--exp)
│   ├── common/                        # context, fuser_eval, kalman, stats, train_helpers, report
│   ├── sanity_and_audit.py            # Split, leakage, sha256 checks, and official-result matching
│   ├── link_uncertainty.py            # LinkNet sigma_hat evaluation (Spearman, quantiles, NLL)
│   ├── fusion_ablation.py             # Ablation: bias vs. sigma-weighting vs. normalization vs. calibration
│   ├── prior_weak_direction.py        # Schur complement, weak direction, mu perturbation, kappa=0
│   ├── online_calibration.py          # Offset tracking (static/step/drift) vs. static training constants
│   ├── augmentation_ablation.py       # NoAug (1) vs. Dropout P0 (9) vs. P1 (17)
│   ├── single_packet_bench.py         # Prior-1pkt / LAGO-1pkt (K=1) / LAGO-1pkt + KF
│   ├── component_ladder.py            # Progression ladder: P0 -> P1 -> L1 -> L2 -> LAGO -> LAGO+Aux
│   ├── temporal_evidence.py           # Inference-time history intervention & window lengths (1, 4, 8, 16)
│   ├── chunk_sensitivity.py           # Sensitivity to (chunk x chunks_per_step)
│   ├── seed_stability.py              # Random-seed variance (prior + LinkNet)
│   ├── baseline_comparison.py         # Comparison vs. Coppens2026 (+KF, +Aug9/17, +Blocks 3-4, bootstrap)
│   └── spatial_breakdown.py           # 3D / XY / Z error breakdown across West / Middle / East zones
├── compare/                           # Cross-variant comparison tables & figures (compare.py)
├── runs/plots/                        # Training and evaluation figures for the `lago` variant
├── cache/                             # (gitignored) Prepared tensors from `prepare` + views.npz
├── exp_runs/                          # (gitignored) JSON outputs, weights, and REPORT.md for experiments/ & baselines/
└── future_work/firmware/              # STM32 / ESP32 firmware for hardware data collection
```

---

## Usage and Quickstart

### Installing and Running the Main Pipeline (`lago_pkg`)

Install dependencies and run either a quick smoke test or the full three-variant training pipeline:

```bash
pip install -r requirements.txt

# Quick end-to-end smoke check (2 folds x 2 epochs -> runs*_smoke/, compare_smoke/)
./run_all.sh <data_dir> --smoke

# Full run across all 3 variants (5 folds x 350 epochs)
./run_all.sh <data_dir>
```

Alternatively, run individual CLI stages step by step:

```bash
python3 lago.py prepare --raw <data_dir>                   # build cache/ (run once)
python3 lago.py run --variant lago                         # lago | sia | sia_cnnae
python3 lago.py plot --variant lago                        # regenerate plots -> runs/plots/
python3 lago.py compare                                    # compare variants -> compare/
python3 lago.py inspect --variant lago --set RACKS --packet 5918
```

### Running the Paper Baseline Reproduction (`baselines/coppens2026`)

Requires `cache/` generated by the `prepare` step:

```bash
python3 -m baselines.coppens2026.train --smoke             # quick check (2 seeds, 2 epochs)
python3 -m baselines.coppens2026.train                     # full 5 seeds x 350 epochs -> exp_runs/baselines/coppens2026/standalone/
```

### Running All or Individual Experiments (`experiments/`)

Requires `cache/` and `runs/` for the target variant:

```bash
# Quick check across all 13 experiments (2 folds x 2 epochs -> exp_runs/lago_smoke/)
python3 -m experiments.runner --smoke

# Full run of all 13 experiments (5 folds x 350 epochs -> exp_runs/lago/REPORT.md)
python3 -m experiments.runner --variant lago

# Run one or more specific experiments (add --force to overwrite existing .json outputs)
python3 -m experiments.runner --exp link_uncertainty fusion_ablation
python3 -m experiments.runner --exp baseline_comparison --force
```

Each experiment module can also be executed directly to print its summary table to the terminal:

| Standalone Command | Experiment Scope | Dependencies |
|---|---|---|
| `python3 -m experiments.sanity_and_audit` | Split, leakage, and sha256 audit; cross-check against `runs/` | `cache/`, `runs/` |
| `python3 -m experiments.link_uncertainty` | LinkNet $\hat{\sigma}$ reliability (Pearson, Spearman, quantile bins, NLL) | `runs/` |
| `python3 -m experiments.fusion_ablation` | Effect of bias, $\hat{\sigma}$-weighting, weight normalization, and calibration | `runs/` |
| `python3 -m experiments.prior_weak_direction` | Schur complement, prior weight along weak direction, $\mu$ perturbation, $\kappa = 0$ | `runs/` |
| `python3 -m experiments.online_calibration` | Offset tracking (`static`/`step`/`drift`) vs. static training-set constants | `runs/` |
| `python3 -m experiments.augmentation_ablation` | `NoAug` (1) vs. `P0` dropout (9) vs. `P1` dropout+offset (17) | Retrains `NoAug`, `P0` |
| `python3 -m experiments.single_packet_bench` | `Prior-1pkt`, `LAGO-1pkt` ($K=1$), and `LAGO-1pkt + KF` | Retrains `window=1` prior |
| `python3 -m experiments.component_ladder` | Component ladder `P0 → P1 → L1 → L2 → LAGO → LAGO+Aux` | Auto-runs `P0` if missing |
| `python3 -m experiments.temporal_evidence` | Inference history intervention (`trunc1..8`, `static`, `foreign`) & `window=4, 8` training | Auto-runs `window=1` if missing |
| `python3 -m experiments.chunk_sensitivity` | Sensitivity to `(chunk × chunks_per_step)`: `12x32`, `48x8`, `24x8`, `24x32` | Retrains 4 configs |
| `python3 -m experiments.seed_stability` | Random-seed variance (`100+f`, `200+f`) for Prior + LinkNet | Retrains 2 extra seeds |
| `python3 -m experiments.baseline_comparison` | `LAGO` vs. `Coppens2026` (+KF, +Aug9/17, +Blocks 2–4, block bootstrap) | Auto-trains `coppens2026` if missing |
| `python3 -m experiments.spatial_breakdown` | 3D / XY / Z error breakdown by zone (`west`, `middle`, `east`) on `RACKS2` | Uses ladder/1pkt/c9 outputs |

All commands above support `--variant <lago|sia|sia_cnnae>` and `--smoke`.

---

## Preliminary Results and Figures

### Input Datasets (from `lago.py prepare`)

| Dataset | Packets (GT within 50 ms) | Mean Anchors / Packet | Master Anchor | Classic TDoA 3D MAE |
|---|---|---|---|---|
| `RACKS` (train + val) | 13,076 | 6.21 | `0x9CD3` | 1.416 m |
| `RACKS2` (test) | 6,888 | 4.92 | `0x1578` | 1.660 m |

Shared anchor set: 15 anchors. `RACKS` includes 2 additional anchors; `RACKS2` includes 6 additional anchors.

### Comparison of the Three Variants (`lago`, `sia`, `sia_cnnae`)

Results on `RACKS` validation (5 contiguous temporal folds, 3D MAE in meters; `J` is the mean across views `S`, `D`, and `O`) and held-out `RACKS2` test:

| Variant | Validation `J` | `S` | `D` | `O` | RACKS2 (5-Model Mean ± SD) | RACKS2 (5-Model Ensemble) |
|---|---|---|---|---|---|---|
| `lago` | 0.2445 | 0.1947 | 0.2394 | 0.2995 | 0.2918 ± 0.0049 | 0.2873 |
| `sia` (`stream`) | **0.2430** | 0.1938 | 0.2389 | 0.2962 | **0.2769 ± 0.0135** | **0.2702** |
| `sia_cnnae` (`stream`) | 0.2454 | 0.1959 | 0.2444 | 0.2961 | 0.2978 ± 0.0250 | 0.2897 |

![Validation and RACKS2 3D MAE comparison across variants](compare/compare_mae.png)
![Prior network loss curve comparison across variants](compare/compare_loss.png)

*(Note: The two figures in `compare/` were generated before renaming the column label from `g3` to `lago`.)*

### Detailed Figures for the `lago` Variant (`runs/plots/`)

![LAGO validation MAE across folds and perturbation views](runs/plots/validation_mae.png)
![LAGO RACKS2 MAE per fold model and stratified groups](runs/plots/racks2_mae.png)
![PriorNet training loss and validation MSE across all 5 folds](runs/plots/prior_loss_all_folds.png)
![LinkNet training NLL and validation MAE across all 5 folds](runs/plots/link_loss.png)

### Experiment Suite Results for `lago` (5 Folds × 350 Epochs)

Excerpted from [`exp_runs/lago/REPORT.md`](exp_runs/lago/REPORT.md) (completed on an RTX 5070 Ti in 3.43 hours with zero errors):

- **Reproducibility & seed stability (`sanity_and_audit`, `seed_stability`):**
  - Reproducing the official `runs/` outputs yields a difference of `3.6e-09` on `J` and `1.0e-06 m` on `RACKS2`.
  - Standard deviation across seeds (`0`, `100`, `200`) on `J` is `0.0113 m` (prior) and `0.0083 m` (LAGO); `RACKS2` MAE reaches `0.292 m` across all 3 seeds.

- **Component ladder (`component_ladder`, 3D MAE in meters):**

| Stage | `(K, κ)` | Validation `J` | `RACKS2` (Mean ± SD) | `RACKS2` Ensemble | CEP90 |
|---|---|---|---|---|---|
| `P0` (Prior-Dropout) | – | 0.357 | 0.398 ± 0.020 | 0.372 | 0.807 |
| `P1` (Prior-Aug) | – | 0.337 | 0.370 ± 0.023 | 0.336 | 0.751 |
| `L1` (+WindowSolver) | `32, 1` | 0.285 | 0.314 ± 0.013 | 0.306 | 0.599 |
| `L2` (+LinkNet) | `32, 0.3` | 0.252 | 0.328 ± 0.014 | 0.321 | 0.614 |
| `LAGO` (Blocks 1–4) | `32, 0.1` | **0.245** | **0.292 ± 0.005** | **0.287** | **0.544** |
| `LAGO+Aux` (+6 auxiliary anchors on RACKS2) | `32, 0.1` | – | 0.211 ± 0.009 | 0.209 | 0.384 |

- **Augmentation & temporal evidence (`augmentation_ablation`, `single_packet_bench`, `temporal_evidence`):**
  - Prior `J`: `NoAug` `1.110` → `P0` `0.357` → `P1` `0.337` (`P0 - NoAug = -0.7531 ± 0.2618`, improved on 5/5 folds).
  - Shortening the temporal window during retraining: `window=1` (`0.447`) → `4` (`0.386`) → `8` (`0.347`) → `16` (`0.337`); every shorter window underperforms `16` on 5/5 folds.
  - Single-packet smoothing: `Prior-1pkt` (`J 0.447`) → `LAGO-1pkt` (`0.378`) → `LAGO-1pkt + KF` (`0.278`, `RACKS2 0.319 m`).

- **Role of Blocks 2–4 (`link_uncertainty`, `fusion_ablation`, `prior_weak_direction`, `online_calibration`):**
  - `LinkNet`: Spearman(`|resid|`, $\hat{\sigma}$) reaches `0.336` (validation) and `0.276` (`RACKS2` with Block 4 constants); $\pm 1\hat{\sigma}$ / $\pm 2\hat{\sigma}$ coverage on validation is `0.735` / `0.944`.
  - `fusion_ablation`: combining `bias`, `weight`, and `calibration` (`J 0.245`) consistently outperforms dropping either or both (`0.338`) on 5/5 folds.
  - `prior_weak_direction`: on 3-anchor packets in validation view `S`, the prior weight share along the weakest direction reaches `0.726`; setting $\kappa = 0$ degrades `J` by `+0.3185 ± 0.2180` (5/5 folds).
  - `online_calibration`: on `RACKS2`, Block 4 (`0.292 m`) outperforms subtracting static per-anchor constants estimated from the training set (`0.393 m`).

- **Comparison with Coppens et al. (IEEE TWC 2026, Config 9) (`baseline_comparison`):**

| Method | Validation `J` | `RACKS2` (Mean ± SD) | `RACKS2` Ensemble | Notes |
|---|---|---|---|---|
| Classic TDoA | 1.840 | 1.660 | 1.660 | Geometric baseline |
| Classic TDoA + Kalman filter | 1.258 | 1.150 | 1.150 | `q=1e-4, r=1.2` |
| Coppens2026 standalone (5 seeds, 30 s blocks) | – | 0.523 ± 0.021 | 0.479 | Paper reports `0.39 m` |
| Config 9 (5 folds) | 0.559 | 0.523 ± 0.025 | 0.464 | Same splits as LAGO |
| Config 9 + Kalman filter | 0.415 | 0.363 ± 0.024 | 0.325 | `LAGO - Config 9+KF = -0.1703` (5/5 folds) |
| Config 9 + Aug17 (`C9-Aug17`) | 0.427 | 0.423 ± 0.031 | 0.378 | Added P1 augmentation |
| `C9-Aug17` + Blocks 2–4 (`K=32, κ=0.1`) | 0.265 | 0.287 ± 0.013 | 0.280 | Coupled with LAGO LinkNet + Solver + Calib |
| **LAGO** (Blocks 1–4) | **0.245** | **0.292 ± 0.005** | **0.287** | Proposed architecture |
