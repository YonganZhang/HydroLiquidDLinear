"""Data loading and leakage-controlled preprocessing for OEDI FPV data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .config import DataConfig, ExperimentConfig


def _parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    date = pd.to_datetime(df["DAY"].astype(str), format="%Y%j", errors="coerce")
    ts = pd.to_datetime(date.astype(str) + " " + df["HOUR"].astype(str), errors="coerce")
    out = df.copy()
    out["_ts"] = ts
    return out.dropna(subset=["_ts"])


def load_site(cfg: DataConfig) -> pd.DataFrame:
    columns = (
        ["DAY", "HOUR"]
        + list(cfg.inverter_cols_for_total)
        + [cfg.inverter_aux_col]
        + list(cfg.irradiance_features)
        + list(cfg.weather_features)
        + list(cfg.water_temp_features)
        + list(cfg.module_temp_columns)
    )
    df = pd.read_csv(cfg.site_csv, usecols=lambda c: c in columns, low_memory=False)
    df = _parse_timestamps(df).set_index("_ts").sort_index()
    numeric_cols = [c for c in df.columns if c not in ("DAY", "HOUR")]
    for col in numeric_cols:
        df[col] = df[col].where(df[col] != cfg.sentinel_value)
        df[col] = df[col].where(df[col] <= cfg.target_max_clip)
    inv_cols = [c for c in cfg.inverter_cols_for_total if c in df.columns]
    df[cfg.target] = df[inv_cols].sum(axis=1, min_count=len(inv_cols))
    df[cfg.target] = df[cfg.target].clip(cfg.target_min_clip, cfg.target_max_clip * len(inv_cols))
    keep_cols = (
        [cfg.target]
        + [c for c in cfg.irradiance_features if c in df.columns]
        + [c for c in cfg.weather_features if c in df.columns]
        + [c for c in cfg.water_temp_features if c in df.columns]
        + [c for c in cfg.module_temp_columns if c in df.columns]
    )
    resampled = df[keep_cols].resample(cfg.resample_rule).mean()
    feature_cols = [c for c in keep_cols if c != cfg.target]
    target_valid = resampled[cfg.target].notna()
    feature_complete = resampled[feature_cols].notna().mean(axis=1) >= 0.8
    return resampled.loc[target_valid & feature_complete].copy()


def build_module_temperature_mean(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    present = [c for c in columns if c in out.columns]
    out["T_MOD_MEAN"] = out[present].mean(axis=1)
    return out


@dataclass
class Normalization:
    mean: np.ndarray
    std: np.ndarray
    columns: tuple[str, ...]


def fit_norm(df: pd.DataFrame, columns: list[str]) -> Normalization:
    arr = df[columns].values.astype(np.float32)
    return Normalization(arr.mean(axis=0), arr.std(axis=0) + 1e-6, tuple(columns))


def apply_norm(df: pd.DataFrame, norm: Normalization) -> np.ndarray:
    arr = df[list(norm.columns)].values.astype(np.float32)
    return (arr - norm.mean) / norm.std


class FPVWindowDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cfg: DataConfig,
        norm_x: Normalization,
        norm_y: Normalization,
        norm_phys: Normalization,
    ):
        self.df = df
        step_minutes = pd.Timedelta(cfg.resample_rule).total_seconds() / 60
        self.lookback_steps = int(cfg.lookback_hours * 60 / step_minutes)
        self.horizon_steps = tuple(int(h * 60 / step_minutes) for h in cfg.horizons_hours)
        self.x = apply_norm(df, norm_x)
        self.y = apply_norm(df, norm_y).squeeze(-1)
        self.phys = apply_norm(df, norm_phys).squeeze(-1)
        self.valid_start_idx = np.arange(0, len(df) - self.lookback_steps - max(self.horizon_steps))

    def __len__(self) -> int:
        return len(self.valid_start_idx)

    def __getitem__(self, idx: int):
        start = self.valid_start_idx[idx]
        end = start + self.lookback_steps
        x_window = self.x[start:end]
        y_target = np.array([self.y[end + h - 1] for h in self.horizon_steps], dtype=np.float32)
        phys_target = self.phys[end - 1]
        return torch.from_numpy(x_window), torch.from_numpy(y_target), torch.tensor(phys_target, dtype=torch.float32)


def prepare_loaders(cfg: ExperimentConfig):
    df = build_module_temperature_mean(load_site(cfg.data), cfg.data.module_temp_columns)
    df = df.dropna(subset=["T_MOD_MEAN"])
    feature_cols = (
        [c for c in cfg.data.irradiance_features if c in df.columns]
        + [c for c in cfg.data.weather_features if c in df.columns]
        + [c for c in cfg.data.water_temp_features if c in df.columns]
    )
    n = len(df)
    i_train = int(n * cfg.data.train_frac)
    i_val = int(n * (cfg.data.train_frac + cfg.data.val_frac))
    df_train = df.iloc[:i_train].copy()
    df_val = df.iloc[i_train:i_val].copy()
    df_test = df.iloc[i_val:].copy()
    train_median = df_train[feature_cols].median()
    for split in (df_train, df_val, df_test):
        split[feature_cols] = (
            split[feature_cols]
            .interpolate(method="time", limit=12)
            .ffill(limit=12)
            .bfill(limit=12)
            .fillna(train_median)
        )
    norm_x = fit_norm(df_train, feature_cols)
    norm_y = fit_norm(df_train, [cfg.data.target])
    norm_phys = fit_norm(df_train, ["T_MOD_MEAN"])
    datasets = {
        "train": FPVWindowDataset(df_train, cfg.data, norm_x, norm_y, norm_phys),
        "val": FPVWindowDataset(df_val, cfg.data, norm_x, norm_y, norm_phys),
        "test": FPVWindowDataset(df_test, cfg.data, norm_x, norm_y, norm_phys),
    }
    generator = torch.Generator().manual_seed(cfg.train.seed)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=cfg.train.batch_size, shuffle=True, drop_last=True, generator=generator),
        "val": DataLoader(datasets["val"], batch_size=cfg.train.batch_size, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=cfg.train.batch_size, shuffle=False),
    }
    meta = {
        "feature_cols": feature_cols,
        "target_col": cfg.data.target,
        "norm_y": norm_y,
        "horizon_steps": datasets["train"].horizon_steps,
        "lookback_steps": datasets["train"].lookback_steps,
        "n_features": len(feature_cols),
        "split_rows": {"train": len(df_train), "val": len(df_val), "test": len(df_test)},
        "window_counts": {k: len(v) for k, v in datasets.items()},
    }
    return loaders, meta
