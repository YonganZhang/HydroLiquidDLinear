"""Evaluation helpers for HydroLiquidDLinear."""

from __future__ import annotations

import numpy as np
import torch


def denorm_y(y_norm: np.ndarray, norm_y) -> np.ndarray:
    return y_norm * norm_y.std + norm_y.mean


@torch.no_grad()
def evaluate(model, loader, meta, device: str = "cpu"):
    model.eval().to(device)
    ys, preds = [], []
    for x, y, _ in loader:
        y_pred, _ = model(x.to(device))
        ys.append(y.numpy())
        preds.append(y_pred.cpu().numpy())
    y_true = denorm_y(np.concatenate(ys, axis=0), meta["norm_y"])
    y_pred = denorm_y(np.concatenate(preds, axis=0), meta["norm_y"])
    metrics = {}
    for i, h in enumerate(meta["horizon_steps"]):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        metrics[f"horizon_{int(h)}_steps"] = {"rmse_kw": rmse, "mae_kw": mae, "r2": r2}
    metrics["rmse_mean_kw"] = float(np.mean([v["rmse_kw"] for v in metrics.values()]))
    metrics["r2_mean"] = float(np.mean([v["r2"] for v in metrics.values()]))
    return metrics
