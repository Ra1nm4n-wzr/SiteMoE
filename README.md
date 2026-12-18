# SiteMoE: Site-Adaptive Mixture-of-Experts for Daily Multi-Site Photovoltaic Power Forecasting

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Built on pyFAST](https://img.shields.io/badge/built%20on-pyFAST-orange.svg)](https://github.com/freepose/pyFAST)
[![Status](https://img.shields.io/badge/Paper-under%20review-lightgrey.svg)](#)

Official PyTorch implementation of **SiteMoE**, a site-adaptive framework for
historical-input, daily-resolution, next-day average photovoltaic (PV) power forecasting across multiple plants.

> Zhuorui Wu, Yonggang Fu — College of Computer Engineering, Jimei University, Xiamen, China

> **Note:** This implementation is built on top of the [pyFAST](https://github.com/freepose/pyFAST) framework
> (*Forecasting And Sparse Time-Series*, MIT License). The `fast/` package in this repository is derived from pyFAST,
> and the `dataset/` loaders follow its conventions; the SiteMoE model itself lives in
> [`fast/model/mts_fusion/ex/sitemoe.py`](fast/model/mts_fusion/ex/sitemoe.py).

---

## Overview

A shared multi-site forecaster must exploit information common to all plants while still accounting for
site-specific characteristics and weather response. SiteMoE addresses this by separating *source modelling*,
*site-level fusion* and *output calibration*:

1. **Two MoE pathways** — one for historical power (AR path), one for historical exogenous variables (EX path).
   Each gate is conditioned on the station embedding and on the mean / std of the input window.
2. **Temporal convolutional pathway** — a lightweight dilated TCN branch for local and multi-scale dynamics.
3. **Station-conditioned dynamic routing** — a router driven by the station embedding weights the AR / EX / TCN paths.
4. **FiLM calibration** — feature-wise scale-and-shift conditioned on the station embedding, followed by a small refinement head.
5. **Auxiliary regularisers** — an NT-Xent contrastive loss on station embeddings and an entropy (diversity) loss on the expert gates,
   added to the supervised MSE objective.

<p align="center">
  <img src="assets/workflow.png" width="95%" alt="SiteMoE framework overview"><br>
  <em>Overall framework: (1) multi-site data preparation and station encoding, (2) AR-MoE / EX-MoE / TCN pathways with
  station-conditioned routing, (3) FiLM calibration and refinement head.</em>
</p>

<p align="center">
  <img src="assets/model_overview.png" width="95%" alt="SiteMoE model internals"><br>
  <em>Internal details of the model.</em>
</p>

## Main Results

Next-day average power, 10-day look-back window, chronological 70 / 10 / 20 split at each observed site
(see the paper for full tables, ablations, significance tests and gate diagnostics).

| Dataset | Region | MAE (SiteMoE) | MAE (TimeMixer) | Relative reduction |
| :------ | :----- | :-----------: | :-------------: | :----------------: |
| ODS032  | Belgium | 70.7999 MW | 72.7539 MW | ≈ 2.7 % |
| PVOD    | China   | 0.8689 kW  | 0.8783 kW  | ≈ 1.1 % |

SiteMoE has only **55.8 K parameters** and sub-millisecond per-sample inference on a V100.

<p align="center">
  <img src="assets/sitemoe_comparison.png" width="90%" alt="SiteMoE predictions on ODS032"><br>
  <em>Predictions vs. ground truth on the pooled ODS032 test samples (the x-axis is a sample index, not continuous time).</em>
</p>

## Repository Structure

```
SiteMoE
├── assets/                     # figures used in this README (taken from the paper)
├── fast/                       # pyFAST-based forecasting framework (training loop, metrics, models)
│   ├── model/
│   │   ├── mts/                # multivariate baselines (TimeMixer, PatchTST, iTransformer, ...)
│   │   └── mts_fusion/
│   │       └── ex/
│   │           └── sitemoe.py  # ★ SiteMoE model
│   ├── train.py                # Trainer (adds the model's self-aware loss to the MSE loss)
│   ├── stop.py                 # early stopping
│   └── metric/                 # MSE / MAE / CV-RMSE / R2 / PCC
├── dataset/                    # dataset registry and loaders (ODS032, PVOD, ...)
├── paper/                      # scripts used to produce the paper experiments
│   ├── energy_v16_photovoltaic.py
│   └── energy_v16_photovoltaic_ex.py   # ★ entry point: models with exogenous variables
└── example/                    # generic forecasting / imputation / classification examples
```

## Installation

```bash
git clone https://github.com/Ra1nm4n-wzr/SiteMoE.git
cd SiteMoE

conda create -n sitemoe python=3.10 -y
conda activate sitemoe

# install a PyTorch build that matches your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Data Preparation

Experiments use two public datasets, aggregated from 15-minute records to **daily** series:

| Dataset | Source |
| :------ | :----- |
| ODS032 (Belgium) | <https://opendata.elia.be/explore/dataset/ods032> |
| PVOD (China)     | <http://dx.doi.org/10.11922/sciencedb.01094> |

The loaders in [`dataset/manage_smt_datasets.py`](dataset/manage_smt_datasets.py) expect the pre-processed
daily archives below under a common `data_root`:

```
<data_root>
└── energy_solar
    ├── opendata_ods032
    │   └── 02_multi_source_sparse.zip     # → 02_multi_source_sparse/[downsample+cubicspline]1day
    └── solener_pvod_2018_2019
        └── 02_multi_source.zip            # → 02_multi_source/[downsample+dropna]1day
```

The default `data_root` is `~/data/time_series` on Linux / macOS and `D:/data/time_series` on Windows;
edit the `data_root = ...` line in the scripts to change it.
Dataset keys: `ods-sparse-1day` (ODS032) and `pvod-1day` (PVOD).
Daily aggregation details are described in the paper.

## Quick Start

All commands are run from the repository root (so that `fast` and `dataset` are importable).

```bash
# Linux / macOS
export PYTHONPATH=$PWD
python paper/energy_v16_photovoltaic_ex.py sitemoe

# Windows (PowerShell)
$env:PYTHONPATH = $PWD
python paper/energy_v16_photovoltaic_ex.py sitemoe
```

The model key is the first CLI argument. Other models with exogenous inputs
(`arx`, `narx-mlp`, `narx-rnn`, `dsar`, `dgr`, `dgdr`, `mvt`, `gainge`, `tspt`, `cabin`) can be run the same way.
To switch dataset, uncomment the corresponding `prepare_smt_datasets(...)` line in `ts_ex()`.

Default training setup: Adam (lr = 1e-4), MSE loss, batch size 32, 10-day input window, 1-day horizon,
chronological 70 / 10 / 20 split per site, seed 2025.

### Using the model directly

```python
import torch
from fast.model.mts_fusion import SiteMoE

model = SiteMoE(
    input_window_size=10, input_vars=1,
    output_window_size=1, output_vars=1,
    ex_vars=14,               # 1 station-id channel + 13 exogenous variables (PVOD)
    num_nodes=10,             # number of sites
    num_experts=32,
    station_embed_dim=32,
    use_contrastive=True,
    use_moe=True,
    use_dynamic_routing=True,
    return_aux=True,
)

x  = torch.randn(8, 10, 1)             # [B, T_in, input_vars]  historical power
ex = torch.randn(8, 10, 14)            # [B, T_in, ex_vars]     ex[..., 0] must be the station id
ex[..., 0] = torch.randint(0, 10, (8, 1)).float()

y = model(x, ex)                       # [B, T_out, output_vars]
aux_loss = model.self_aware_loss       # contrastive_weight * L_con + diversity_weight * L_div
```

`SiteMoE.forward(x, ex)` returns the forecast; the regularisation term is exposed as `model.self_aware_loss`
(components: `model.contrastive_loss`, `model.diversity_loss`; diagnostics: `model.aux`) and is added to the
training loss by [`fast/train.py`](fast/train.py).

### Ablation switches

| Argument | Effect when disabled |
| :------- | :------------------- |
| `use_dynamic_routing` | replaces station-conditioned routing with static learnable softmax weights |
| `use_contrastive`     | removes the NT-Xent station-embedding regulariser |
| `return_aux=False`    | disables all auxiliary losses (pure supervised objective) |

## Acknowledgements

This project is implemented on top of **[pyFAST](https://github.com/freepose/pyFAST)** —
*pyFAST: A Modular PyTorch Framework for Time Series Modeling with Multi-source and Sparse Data*
([arXiv:2508.18891](https://arxiv.org/abs/2508.18891)). We thank the pyFAST authors for releasing the framework.
The training loop, data pipeline, metrics and baseline models in `fast/` and `dataset/` originate from pyFAST;
the SiteMoE model and the experiment scripts in `paper/` are the contribution of this repository.

## License

This repository builds on pyFAST, which is released under the MIT License. Please add a `LICENSE` file before publishing
(MIT is the natural choice) and retain the original pyFAST copyright notice.

## Contact

Zhuorui Wu — zhuoruiwu@jmu.edu.cn
