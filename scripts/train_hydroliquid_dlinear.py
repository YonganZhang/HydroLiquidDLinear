#!/usr/bin/env python
"""Train and evaluate HydroLiquidDLinear on the OEDI Altamonte FPV CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hydroliquid_dlinear import HydroLiquidDLinear
from hydroliquid_dlinear.config import ExperimentConfig
from hydroliquid_dlinear.data import prepare_loaders
from hydroliquid_dlinear.evaluate import evaluate
from hydroliquid_dlinear.train import set_seed, train_one


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/FPV_Altamonte_FL_data.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/seed0"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = ExperimentConfig()
    cfg.data.site_csv = args.data
    cfg.train.seed = args.seed
    cfg.train.device = args.device
    set_seed(args.seed)
    loaders, meta = prepare_loaders(cfg)
    model = HydroLiquidDLinear(
        n_features=meta["n_features"],
        n_horizons=len(meta["horizon_steps"]),
        lookback=meta["lookback_steps"],
        kernel_size=cfg.model.kernel_size,
        cfc_hidden=cfg.model.cfc_hidden,
        dropout=cfg.model.dropout,
    )
    train_info = train_one(model, loaders, meta, cfg, args.output)
    state = torch.load(train_info["ckpt_file"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    metrics = evaluate(model, loaders["test"], meta, cfg.train.device if torch.cuda.is_available() else "cpu")
    payload = {"train": train_info, "test": metrics, "meta": {k: v for k, v in meta.items() if k not in ("norm_y",)}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "test_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["test"], indent=2))


if __name__ == "__main__":
    main()
