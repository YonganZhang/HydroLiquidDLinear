# Reproducibility

## Canonical Setting

| Item | Value |
|---|---|
| Lookback | 48 time steps |
| Time step | 15 min |
| Forecast horizons | 1 h and 6 h |
| Input channels | 11 |
| Optimiser | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-5 |
| Batch size | 64 |
| Max epochs | 50 |
| Early stopping | validation loss, patience 12 |
| Gradient clipping | unit norm |
| DLinear kernel | 9 |
| CfC hidden units | 16 |
| Physics loss weight | 0.03 |

## Environment

The manuscript experiments were run with Python 3.10, PyTorch 2.x, `ncps` 0.0.2, pandas 2.x, NumPy 2.x, and SciPy 1.11+. The exact package state should be captured in any new run by exporting:

```bash
python -V
pip freeze > runs/seed0/pip-freeze.txt
```

## Released Logs

The released logs are in [`../results/logs`](../results/logs).

- `run_k9.log` records the 10-seed HydroLiquidDLinear summary.
- `physv2_k9_10seed.tsv` records per-seed R2 and RMSE values.

The public code does not release internal baseline training implementations. Baseline metrics are included only as the paper comparison table.
