# PACR

PACR is a PyTorch implementation of **Phase-Aligned Cycle Retrieval and Residual-Space Correction** for long-horizon multivariate time-series forecasting.

The repository contains only the source code and training scripts needed to run PACR. Datasets, checkpoints, logs, experiment result files, and manuscript materials are not included.

## Architecture

![PACR architecture](assets/pacr_architecture.png)

## Environment

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The code was developed with Python 3.10+ and PyTorch. CUDA is optional but recommended for the larger Traffic, Electricity, and Solar settings.

## Data Layout

Place datasets under `datasets/` using the following layout:

```text
datasets/
  ETT-small/
    ETTh1.csv
    ETTh2.csv
    ETTm1.csv
    ETTm2.csv
  weather/
    weather.csv
  electricity/
    electricity.csv
  traffic/
    traffic.csv
  Solar/
    solar_AL.txt
```

`datasets/` is intentionally ignored by Git.

## Training

Run one dataset script:

```bash
bash scripts/etth1.sh
```

Run all default training scripts:

```bash
bash scripts/run_all.sh
```

Each script calls `run.py` with `--model PACR`. By default, experiment records are appended to `result.txt`; use `RESULT_PATH` to redirect output:

```bash
RESULT_PATH=logs/pacr_etth1.txt bash scripts/etth1.sh
```

## Main Files

- `models/PACR.py`: PACR model implementation.
- `run.py`: training and evaluation entry point.
- `exp/`: experiment loop.
- `data_provider/`: dataset loaders.
- `utils/`: metrics, schedules, early stopping, and logging helpers.
- `scripts/`: training and diagnostic launch scripts.

## Notes

The scripts do not include hard-coded target MSE/MAE records. They only define training configurations and write runtime metrics produced by `run.py`.
