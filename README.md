# CalRatio BDT

This repo brings together all the code used to train and test the CalRatio BDT. It's organized into a few sections:

1. data_fetch

## Setup

Install it editable into your venv:

```bash
pip install -e ".[dev]"
```

## Running fetch (data_fetch)

This command will get back parquet files that have the information needed in training.

```bash
fetch -v
```

(Uses `data_fetch/samples.yaml` by default; pass a different path as an argument to override.)