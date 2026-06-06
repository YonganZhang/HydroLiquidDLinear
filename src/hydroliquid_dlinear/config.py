"""Experiment configuration for HydroLiquidDLinear."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    site_csv: Path = Path("data/FPV_Altamonte_FL_data.csv")
    resample_rule: str = "15min"
    lookback_hours: float = 12.0
    horizons_hours: tuple[float, float] = (1.0, 6.0)
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    target: str = "INV_TOTAL_4"
    inverter_cols_for_total: tuple[str, ...] = ("INV1PW", "INV2PW", "INV3PW", "INV4PW")
    inverter_aux_col: str = "INV5PW"
    target_min_clip: float = 0.0
    target_max_clip: float = 1000.0
    sentinel_value: float = 32767.0
    irradiance_features: tuple[str, ...] = ("FPOAI1", "FPOAI2", "FSPIRR")
    weather_features: tuple[str, ...] = ("FPVDBT", "FPV_RH", "FWINDA", "FRAIRP", "FPRECT")
    water_temp_features: tuple[str, ...] = ("WTPLOW", "WTPMID", "WTPDEP")
    module_temp_columns: tuple[str, ...] = (
        "NWPTMA", "NWPTMB", "NWPTMC",
        "SWPTMA", "SWPTMB", "SWPTMC",
        "SEPTMA", "SEPTMB", "SEPTMC",
        "NEPTMA", "NEPTMB", "NEPTMC",
        "MDPTMA", "MDPTMB", "MDPTMC",
    )


@dataclass
class ModelConfig:
    dropout: float = 0.1
    physics_loss_weight: float = 0.03
    kernel_size: int = 9
    cfc_hidden: int = 16


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 50
    early_stop_patience: int = 12
    seed: int = 0
    num_workers: int = 4
    device: str = "cuda"


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
