# HBT ML tests

![Python version](https://img.shields.io/badge/Python-%E2%89%A53.13-blue)

## Project setup

Before running the code, make sure to export environment variables:

- `HBTML_DATA_DIR`: General data directory for mc, models, tensorboard logs, cache. Each path can also be specified by
  dedicated variables below. Required.
- `HBTML_MC_DIR`: Directory containing the input files. Defaults to `$HBTML_DATA_DIR/mc`. Optional.
- `HBTML_MODEL_DIR`: Directory for saving models. Defaults to `$HBTML_DATA_DIR/models`. Optional.
- `HBTML_TENSORBOARD_DIR`: Directory for saving tensorboard logs. Defaults to `$HBTML_DATA_DIR/tensorboard`. Optional.
- `HBTML_CACHE_DIR`: Directory for saving file caches. Defaults to `$HBTML_DATA_DIR/cache`. Optional.

Setup locally in an environment with Python 3.13 installed:

```bash
pip install -e .[dev] --extra-index-url https://download.pytorch.org/whl/cu126
pre-commit install
```

## Train a model

```bash
# simple MLP
python src/hbtml/models/mlp.py --help

# transformer
python src/hbtml/models/transformer.py --help
```
