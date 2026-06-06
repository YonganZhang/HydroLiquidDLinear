"""Training utilities for HydroLiquidDLinear."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one(model, loaders, meta, cfg, output_dir: Path):
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    criterion = nn.MSELoss()
    feature_index = {c: i for i, c in enumerate(meta["feature_cols"])}
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = output_dir / "hydroliquid_dlinear.pt"
    history_file = output_dir / "train_history.json"
    best_val = float("inf")
    bad_epochs = 0
    history = []
    start = time.time()
    for epoch in range(cfg.train.epochs):
        model.train()
        train_loss = 0.0
        train_n = 0
        for x, y, t_mod in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            t_mod = t_mod.to(device)
            y_pred, t_mod_pred = model(x)
            power_loss = criterion(y_pred, y)
            phys_data = criterion(t_mod_pred, t_mod)
            phys_res = model.physics_residual(x, t_mod_pred, feature_index).mean()
            loss = power_loss + cfg.model.physics_loss_weight * (phys_data + 0.5 * phys_res)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            train_n += x.size(0)
        val_loss = 0.0
        val_n = 0
        model.eval()
        with torch.no_grad():
            for x, y, _ in loaders["val"]:
                x = x.to(device)
                y = y.to(device)
                y_pred, _ = model(x)
                loss = criterion(y_pred, y)
                val_loss += loss.item() * x.size(0)
                val_n += x.size(0)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(train_n, 1),
            "val_loss": val_loss / max(val_n, 1),
            "elapsed_sec": time.time() - start,
        }
        history.append(row)
        if row["val_loss"] < best_val - 1e-5:
            best_val = row["val_loss"]
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": best_val}, ckpt_file)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.train.early_stop_patience:
                break
    history_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"best_val_loss": best_val, "ckpt_file": str(ckpt_file), "history_file": str(history_file)}
