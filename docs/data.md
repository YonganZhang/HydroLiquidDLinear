# Data

This repository does not redistribute the raw OEDI file. The data are publicly available from OEDI 6179 under CC BY 4.0.

- Source: <https://data.openei.org/submissions/6179>
- DOI: <https://doi.org/10.25984/2441306>
- Dataset title: High-Resolution Floating Solar PV Data
- Data publisher: University of Central Florida - Florida Solar Energy Center
- Project: Floating Photovoltaic System Performance and Reliability
- Site used here: Altamonte main site
- Native cadence: 5 min
- Modelling cadence: 15 min mean

## Input Variables

HydroLiquidDLinear uses 11 predictor channels.

| Group | Columns |
|---|---|
| Irradiance | `FPOAI1`, `FPOAI2`, `FSPIRR` |
| Meteorology | `FPVDBT`, `FPV_RH`, `FWINDA`, `FRAIRP`, `FPRECT` |
| Water temperature | `WTPLOW`, `WTPMID`, `WTPDEP` |

The target is the sum of `INV1PW`, `INV2PW`, `INV3PW`, and `INV4PW`.

The physics head is supervised by the mean of 15 module-temperature channels:

`NWPTMA`, `NWPTMB`, `NWPTMC`, `SWPTMA`, `SWPTMB`, `SWPTMC`, `SEPTMA`, `SEPTMB`, `SEPTMC`, `NEPTMA`, `NEPTMB`, `NEPTMC`, `MDPTMA`, `MDPTMB`, `MDPTMC`.

These module-temperature channels are not used as ordinary predictor inputs.

## Preprocessing Contract

1. Parse timestamps from `DAY` and `HOUR`.
2. Replace SCADA sentinel value `32767` with missing values.
3. Construct the four-inverter total power target.
4. Resample retained variables to 15 min means.
5. Keep target-valid rows with at least 80 percent predictor availability.
6. Split chronologically into train, validation, and test partitions.
7. Interpolate predictor gaps inside each split only.
8. Use training-split median for residual missing predictor values.
9. Fit normalisation statistics on the training split only.
10. Construct 48-step lookback windows with 1 h and 6 h forecast targets.

This order is intentional. Imputation and standardisation are performed after splitting to avoid future information leakage.
