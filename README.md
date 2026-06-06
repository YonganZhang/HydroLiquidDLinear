<div align="center">

# HydroLiquidDLinear

**A compact liquid residual forecaster for edge-side floating photovoltaic power prediction**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Data-OEDI%206179-blue)](https://data.openei.org/submissions/6179)
[![DOI](https://img.shields.io/badge/Data%20DOI-10.25984%2F2441306-blue)](https://doi.org/10.25984/2441306)

</div>

HydroLiquidDLinear is the public implementation of a lightweight forecasting pipeline for short-term floating photovoltaic power prediction. The model combines a DLinear trend-seasonal trunk, a closed-form continuous-time liquid residual branch, and a water-thermal physics head supervised by module temperature.

The goal is not to release every internal benchmark script. This repository focuses on the proposed model, the leakage-controlled data pipeline, the training and evaluation path, and the logs needed to reproduce the reported HydroLiquidDLinear runs.

## Highlights

- **Edge-oriented architecture** with 14k trainable parameters.
- **Two-horizon FPV forecasting** for 1 h and 6 h ahead power prediction.
- **FPV-specific inputs** from irradiance, meteorology, and three-depth water temperature.
- **Hydrothermal regularisation** through a module-temperature physics head.
- **Public data route** using the OEDI 6179 Altamonte floating-PV site.
- **Reproducibility artifacts** including 10-seed result tables, test metrics, package versions, and training logs.

## Model

HydroLiquidDLinear has three cooperating parts.

1. A DLinear trunk decomposes the 48-step input window into trend and seasonal components.
2. A compact CfC liquid residual branch supplies the nonlinear short-horizon correction.
3. A module-temperature physics head constrains the shared hidden state with a simplified water-thermal balance.

The public configuration uses a 12 h lookback window at 15 min resolution, 11 predictor channels, a DLinear moving-average kernel of 9, CfC hidden size 16, and two forecast horizons at 1 h and 6 h.

## Reported Results

| Model | Params | R2 1h | R2 6h | RMSE 1h | RMSE 6h |
|---|---:|---:|---:|---:|---:|
| HydroLiquidDLinear | 14,271 | 0.729 | 0.503 | 95.2 | 128.4 |
| Informer | 332,546 | 0.749 | 0.420 | 91.6 | 138.6 |
| DLinear | 2,116 | 0.658 | 0.492 | 106.8 | 129.8 |
| Temporal Fusion Transformer | 414,602 | 0.705 | 0.418 | 99.1 | 139.1 |
| Vanilla CfC | 72,866 | 0.723 | 0.366 | 96.1 | 145.1 |

The full comparison table is available in [`results/final_r2_table.csv`](results/final_r2_table.csv). The public code contains the HydroLiquidDLinear implementation and pipeline. Baseline and ablation training implementations are not included in this release.

## Data

The experiments use the **High-Resolution Floating Solar PV Data** dataset in OEDI submission 6179, released by the University of Central Florida - Florida Solar Energy Center under CC BY 4.0.

- Dataset page: <https://data.openei.org/submissions/6179>
- DOI: <https://doi.org/10.25984/2441306>
- Site used in the paper: Altamonte main floating-PV site
- Prediction target: four-inverter total AC power
- Inputs: 3 irradiance channels, 5 meteorological channels, and 3 water-temperature channels
- Physics supervision: mean module temperature from 15 module-temperature channels

See [`docs/data.md`](docs/data.md) for the exact field mapping and preprocessing contract.
See [`docs/citation.md`](docs/citation.md) for BibTeX entries.

## Quick Start

```bash
git clone https://github.com/YonganZhang/HydroLiquidDLinear.git
cd HydroLiquidDLinear
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Download the OEDI 6179 Altamonte CSV and place it at:

```text
data/FPV_Altamonte_FL_data.csv
```

Then train one seed:

```bash
python scripts/train_hydroliquid_dlinear.py \
  --data data/FPV_Altamonte_FL_data.csv \
  --output runs/seed0 \
  --seed 0
```

The script writes `train_history.json`, `hydroliquid_dlinear.pt`, and `test_metrics.json` under the selected run directory.

## Reproducibility

The paper uses chronological 70/15/15 splitting, train-only standardisation statistics, split-local interpolation, AdamW optimisation, early stopping on validation loss, and deterministic seeding. The canonical configuration is in [`configs/default.yml`](configs/default.yml).

Published artifacts:

- [`results/logs/run_k9.log`](results/logs/run_k9.log): 10-seed training and test summary for HydroLiquidDLinear.
- [`results/logs/physv2_k9_10seed.tsv`](results/logs/physv2_k9_10seed.tsv): per-seed HydroLiquidDLinear metrics.
- [`results/final_r2_table.csv`](results/final_r2_table.csv): reported model comparison table.
- [`docs/reproducibility.md`](docs/reproducibility.md): environment and leakage-control details.

## Repository Layout

```text
src/hydroliquid_dlinear/   public model, data pipeline, training and evaluation helpers
scripts/                   command-line entry point
configs/                   canonical experiment settings
docs/                      data, reproducibility, availability, and method notes
results/                   released metrics and logs
```

## Citation

The manuscript is under preparation. A BibTeX entry will be added after the public preprint or article record is available.
