# Machine Learning for Human Factors Analysis in Railway Safety Reports

This repository trains a fully connected neural network (MLP) for multiclass
classification on tabular CSV data. It includes CSV loading, train-only feature
preprocessing, model training, and validation metrics.

## Requirements

- Python 3.10 or newer
- pip
- PyTorch, installed for your platform (CPU or CUDA)

From the project root, create and activate a virtual environment in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn tqdm
```

Install PyTorch separately using the command recommended by the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).
The code uses CUDA when available and otherwise runs on CPU.

## Dataset format

The only dataset choice currently configured is `A`. Place its CSV partitions
in `datasets/processed/A/` with these exact names:

```text
datasets/
└── processed/
    └── A/
        ├── A_training.csv
        ├── A_validation.csv
        └── A_test.csv
```

Each CSV must have a header row, at least one feature column, and a target
column named `label`. Column names are stripped of surrounding whitespace and
normalized to lowercase when loaded. Each partition must contain data, and
`label` cannot contain missing values. The training and validation feature
columns must match in both names and order.

Numeric and boolean features are median-imputed and standardized using
Z-score scaling. Other feature columns are imputed with their most frequent
value and one-hot encoded. Preprocessing is fitted only on the training
partition and reused for validation.

The repository currently includes small synthetic CSVs for trying the
pipeline. Replace them with your own partitions when ready. The test partition
can be loaded with `load_processed_split("A", "test")`; it is not used during
the training or validation loop.

## Train

From the project root:

```powershell
python train.py --dataset A
```

The default run uses 10 epochs, batch size 3, learning rate `0.0001`, SGD
momentum `0.5`, seed 42, and FP32 precision. For a quicker smoke test:

```powershell
python train.py --dataset A --epochs 1 --batch-size 128
```

Supported options:

| Option | Default | Description |
| --- | ---: | --- |
| `--dataset` | Required | Dataset choice; currently only `A` |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size`, `-b` | `3` | Samples per batch |
| `--num-workers`, `-j` | `0` | DataLoader worker processes |
| `--precision` | `FP32` | `FP32`, `FP16`, or `BF16`; AMP is used only on CUDA |
| `--seed` | `42` | Random seed |
| `--lr` | `0.0001` | SGD learning rate |
| `--momentum` | `0.5` | SGD momentum |
| `--output` | `checkpoints` | Reserved output directory argument |

Training prints loss and Macro-F1 for training and validation after each epoch.
The current training script does not yet save model checkpoints.


## RQ1: how well do the coded fields classify the six event types?

`scripts/run_baselines.py` trains three classic models, Logistic Regression, Random Forest and
XGBoost, on the 249 coded fields (human factors, environment, personnel, operations).
Each event type gets its own yes/no model, since a report can have more than one.

How it works:
- **Data:** IDs, dates, text, the answer columns (Events, Assessments, Component) and four leakage
  fields (emergency brakes, penalty brakes, speed restriction, temporary restriction type) are removed.
  Per-person fields are merged into one set.
- **Split:** 70/15/15 (7,182 / 1,539 / 1,540 reports), stratified on the six-label combination,
  with duplicate narratives kept in the same part. Every script uses this same split.
- **Blanks** are filled with the training median, and columns are scaled to between -1 and 1 (fit on training only).
- **Tuning:** each model's settings are picked by validation average precision (AP), and each event's
  yes/no cutoff by validation F1. The test set is scored once.

From the repo root (needs `src/.env` with `DATA_PATH`):

```powershell
python scripts/run_baselines.py                   # all three models, a few minutes
python scripts/run_baselines.py --models LogReg   # quick test
```

Results are saved to `results/results_per_label.csv` (precision, recall, F1, AP and cutoff per model
and event type).

| Model | Average F1 | Mean AP |
| --- | ---: | ---: |
| Logistic Regression | 0.629 | 0.634 |
| Random Forest | 0.615 | 0.649 |
| XGBoost | 0.627 | 0.657 |


## RQ2: does report text help?

`scripts/run_rq2_text.py` uses the same 249 coded fields, the same 70/15/15 split and the same
tuning as RQ1 (`scripts/run_baselines.py`), and adds TF-IDF word features from the report text.
TF-IDF is fit on the training reports only.

| Subset | Settings compared |
| --- | --- |
| All reports (1,540 test) | Structured · Structured + Narrative · Structured + Synopsis |
| Callback subset (4,698 reports with a real narrative and callback; 732 test) | Structured · Structured + Narrative · Structured + Narrative + Callback |

The synopsis and callbacks are written by NASA analysts and often name the event, so they are an
upper bound; the reporter's narrative is the main comparison.

From the repo root (needs `src/.env` with `DATA_PATH`, like RQ1):

```powershell
python scripts/run_rq2_text.py                  # LogReg + XGBoost, about 45 minutes
python scripts/run_rq2_text.py --models LogReg  # quick test, under a minute
```

Results are saved to `results/rq2_per_label.csv` with the same columns as RQ1, plus `subset`.

| Inputs | LogReg F1 / AP | XGBoost F1 / AP |
| Structured (RQ1) | 0.629 / 0.634 | 0.627 / 0.657 |
| Structured + Narrative | 0.798 / 0.862 | 0.820 / 0.885 |
| Structured + Synopsis (upper bound) | 0.831 / 0.886 | 0.838 / 0.891 |
| Callback subset: Structured + Narrative | 0.763 / 0.829 | 0.816 / 0.865 |
| Callback subset: + Callback | 0.812 / 0.859 | 0.838 / 0.895 |

Adding the reporter's narrative raises average F1 from 0.63 to 0.82 (XGBoost).

## Repository layout

```text
data/
  data_loading.py       CSV partition loading and label encoding
  preprocessing.py      Imputation, categorical encoding, and Z-score scaling
datasets/
  raw/                  Source datasets
  processed/A/          Processed training, validation, and test CSVs
models/
  MLP.py                Fully connected classifier
utilis/
  loss.py               Cross-entropy loss
  metrics.py            Macro-F1 metric
eval.py                 Validation loop and metrics
train.py                CLI training entry point
preprocessing_data.py   One-time data preparation (features, labels, split, report text)
scripts/run_baselines.py   RQ1: LogReg, Random Forest, XGBoost on the coded fields
scripts/run_rq2_text.py    RQ2: coded fields + TF-IDF of the report textpreprocessing_data.py   Placeholder for the one-time data preparation script
```

## Current limitations

- Only dataset choice `A` is enabled.
- `preprocessing_data.py` is currently a placeholder; prepare the processed
  CSV partitions separately.
- Dataset files are excluded from Git by `.gitignore`, so add or copy them
  locally before running the training command.
- There is no standalone test evaluation command or checkpoint saving yet.
