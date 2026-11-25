# HBT ML tests

![Python version](https://img.shields.io/badge/Python-%E2%89%A53.13-blue)

## Project setup

Before running the code, make sure to export two environment variables:

- `HBTML_DATA_DIR`: Directory containing the input root files for subsequent conversion.

Setup locally in an environment with Python 3.13 installed:

```bash
pip install -e .[dev] --extra-index-url https://download.pytorch.org/whl/cu126
pre-commit install
```
