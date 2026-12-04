# Machine Learning for Human Factors Analysis in Railway Safety Reports
 
Team 12, CSCI 6379 Deep Learning (UTRGV).
 
We classify six recorded event categories in NASA C3RS railway close-call reports, using the
structured "coded fields" (human factors, environment, personnel, operations) and the reporters'
own narratives. A report can have several events, so every model makes six yes/no predictions
(multi-label).
 
| Research question | Where |
| --- | --- |
| **RQ1:** how well do the coded fields alone classify the six events? | `scripts/run_baselines.py`, `train.py` (FT-Transformer) |
| **RQ2:** does adding report text help? | `scripts/run_text.py` (TF-IDF), `notebooks/text_transformer.ipynb` (BERT), `notebooks/fusion*.ipynb` |
| **RQ3:** which coded fields matter most? | `scripts/run_importance.py` (permutation importance) |
 
## Setup
 
Python 3.10 or newer. From the repo root:
 
```powershell
python -m pip install -r requirements.txt
```
 
Install PyTorch for your platform (CPU or CUDA) with the
[official PyTorch selector](https://pytorch.org/get-started/locally/) if `pip` does not pick the right build.
 
Put the raw C3RS export at `data/raw/c3rs-craft.csv` and create `src/.env` with:
 
```text
DATA_PATH=../data/raw/c3rs-craft.csv
```
 
The raw data, processed CSVs and checkpoints are not in git (see `.gitignore`).
 
## Data preparation
 
```powershell
python preprocessing_data.py
```
 
`preprocessing_data.py` reads the raw CSV and builds the model inputs:
 
- Removes IDs, dates, text, the answer columns (Events, Assessments, Component) and four leakage
  fields (emergency brakes, penalty brakes, speed restriction, temporary restriction type).
- Merges the per-person fields into one set, turns checkboxes into 0/1, experience ranges into
  numbers ("3-5" → 4, "31+" → 35), "2:45" hours into 2.75, and puts visibility on a log scale.
- Splits the reports 70/15/15 (7,182 / 1,539 / 1,540), stratified on the six-label combination,
  with duplicate narratives kept in the same part. **Every model uses this same split**
  (`make_split`; the report IDs are saved in `results/split_acn.csv`).
 
It writes `datasets/processed/A/A_{training,validation,test}.csv`: 249 features plus six
`label: <event>` columns (1 = the event was recorded, 0 = not).
 
## How every model is scored
 
- Model choices use validation only: the baselines pick their settings by validation average
  precision (AP); the neural networks keep the epoch with the best validation mean AP.
- Each event's yes/no cutoff is picked on validation, then applied to test (`score_event` in
  `utilis/metrics.py`, shared by every script and notebook).
- The test set is scored once: precision, recall, F1 and AP per event. "Average F1" is the mean of
  the six per-event F1 scores.
 
The test set has 1,540 reports. Differences of about 0.01–0.02 between models are within noise.
 

## RQ1: coded fields only
 
```powershell
python scripts/run_baselines.py                   # LogReg, Random Forest, XGBoost; a few minutes
python scripts/run_baselines.py --models LogReg   # quick test
python train.py --dataset A                       # FT-Transformer (GPU recommended)
python train.py --dataset A --seeds 42 43 44 45 46
```
 
The baselines train one yes/no model per event. Results go to `results/tabular_only/baselines/`.
 
`train.py` trains one `rtdl_revisiting_models.FTTransformer` that predicts all six events at once
(six outputs, binary cross-entropy), with the library's default architecture and optimizer
(AdamW, learning rate 1e-4). Counts, experience, visibility and hours into shift are continuous
inputs (median imputation and standardization fit on training only); each checkbox is a
categorical input. Up to 60 epochs, batch size 64, patience 8. With several seeds, their
probabilities are averaged. Results go to `results/tabular_only/`; checkpoints to
`checkpoints/<experiment>/`.
 
| Model | Average F1 | Mean AP |
| --- | ---: | ---: |
| Logistic Regression | 0.629 | 0.634 |
| Random Forest | 0.615 | 0.649 |
| XGBoost | 0.627 | 0.657 |
| FT-Transformer (5-seed average) | 0.643 | 0.667 |
 
All models score about the same, so the limit is the information in the coded fields, not the
model. Station Operations is easy (F1 ≈ 0.89); temporary speed restrictions are hardest (≈ 0.53).
 

## RQ2: does report text help?
 
### TF-IDF with the RQ1 models
 
`scripts/run_text.py` uses the same 249 coded fields, split and tuning as RQ1 and adds TF-IDF word
features from the report text (fit on the training reports only).
 
```powershell
python scripts/run_text.py                  # LogReg + XGBoost, about 45 minutes on CPU
python scripts/run_text.py --models LogReg  # quick test, under a minute
```
 
Results are saved to `results/rq2_per_label.csv`.
 
| Inputs | LogReg F1 / AP | XGBoost F1 / AP |
| --- | ---: | ---: |
| Structured (RQ1) | 0.629 / 0.634 | 0.627 / 0.657 |
| Structured + Narrative | 0.798 / 0.862 | 0.820 / 0.885 |
| Structured + Synopsis (upper bound) | 0.831 / 0.886 | 0.838 / 0.891 |
| Callback subset: Structured + Narrative | 0.763 / 0.829 | 0.816 / 0.865 |
| Callback subset: + Callback | 0.812 / 0.859 | 0.838 / 0.895 |
 
The callback subset is the 4,698 reports with a real narrative and a follow-up interview (732 test).
The synopsis and callbacks are written by NASA analysts and often name the event, so they are an
upper bound; the reporter's narrative is the main comparison.
 
### BERT and fusion with the FT-Transformer (GPU)
 
Run these notebooks in order. Each checks that it uses the shared split before training, and
writes its test scores to `results/seeds/<experiment>/seed_<seed>.csv` plus a `summary.md`.
 
| Notebook | Model |
| --- | --- |
| `notebooks/fttransformer.ipynb` | FT-Transformer on the coded fields (saves its CLS vectors for fusion) |
| `notebooks/text_transformer.ipynb` | `bert-base-uncased` fine-tuned on the reporter narratives (512 tokens), CLS → six outputs |
| `notebooks/fusion.ipynb` | Both trained encoders frozen; FT-Transformer CLS and BERT CLS each projected to 256, normalized, joined, then one linear layer |
| `notebooks/fusion_cross_attention.ipynb` | Same, but BERT's CLS first attends to the FT-Transformer's field tokens (8 heads) |
 
Set `TRAIN_SEED` and `GPU` in the first cells. Fusion needs the FT-Transformer and BERT
checkpoints of the same seed.
 
| Model (seed 42) | Inputs | Average F1 | Mean AP |
| --- | --- | ---: | ---: |
| XGBoost + TF-IDF | fields + narrative | 0.820 | 0.885 |
| BERT | narrative | 0.836 | 0.892 |
| Fusion (frozen) | fields + narrative | 0.836 | 0.894 |
| Cross-attention fusion (frozen) | fields + narrative | 0.837 | 0.890 |
 
Adding the narrative raises average F1 from about 0.63 to 0.82–0.84. The biggest gains are on the
events that were hardest from the coded fields (temporary speed restriction 0.51 → 0.86–0.88,
emergency/penalty brake 0.55 → 0.88). Once the narrative is used, adding the coded fields
changes the scores by less than the noise.
 
`scripts/compare_encoders.py` compares frozen `bert-base-uncased`, `distilbert-base-uncased` and
`roberta-base` (mean token vectors + logistic regression, validation AP only) to choose the text
encoder. Results go to `results/encoder_comparison/`.


## RQ3: which coded fields matter most?

```powershell
python scripts/run_importance.py               # about 1–2 minutes on CPU
python scripts/run_importance.py --repeats 2   # quicker, a bit noisier
```

`scripts/run_importance.py` uses XGBoost (best mean AP in RQ1) with the same features, split,
scaling and tuning as `run_baselines.py`. For each event it shuffles one field, one question
(e.g. all "Location" checkboxes), or one whole group in the test set, 5 times, and measures how much
test AP drops. A bigger drop means the model relies on it more. Results go to
`results/rq3_importance/` (`summary.md` in git, `importance.csv` local).

| Group | Fields | AP drop (average of the six events) |
| --- | ---: | ---: |
| Operations | 101 | 0.267 |
| Human factors | 12 | 0.153 |
| Personnel | 102 | 0.098 |
| Environment (incl. time of day) | 34 | 0.007 |

| Event | Most important field | AP drop |
| --- | --- | ---: |
| Station Ops | Location: Passenger Station | 0.044 |
| Speed - MAS | Location: Passenger Station | 0.076 |
| Emerg/Penalty Brake | RulesInEffect: Positive Train Control | 0.051 |
| Mechanical (less) | HumanFactors: Human - Machine Interface | 0.234 |
| Signal - OBCS | HumanFactors: Human - Machine Interface | 0.282 |
| Speed - TSR | TrainActivity: Enroute | 0.065 |

Operations fields (where the train was and what it was doing) matter most overall. The human
factors are only 12 fields but rank second, driven by "Human - Machine Interface" for the
mechanical and signal events. Environment and time of day barely matter. Groups are shuffled as a
whole, so a group's drop can be bigger than the sum of its fields' drops.
 
## Results folders
 
```text
results/
  split_acn.csv                 report ID → training / validation / test
  tabular_only/                 FT-Transformer (train.py): seed CSVs + summary.md
    baselines/                  LogReg, Random Forest, XGBoost (run_baselines.py)
    notebook/                   FT-Transformer from the notebook
  text_only/, fusion_frozen/, fusion_cross_attention/   summary.md of each experiment
  seeds/<experiment>/seed_42.csv                       per-event test scores of each notebook run
  rq2_per_label.csv             TF-IDF results (run_text.py; not in git)
  rq3_importance/               permutation importance (run_importance.py): summary.md + importance.csv
```
 
Results are never overwritten: if a folder already has results, the run writes to a new numbered
folder (`baselines_2/`, ...) and prints which one it used. Git keeps the `summary.md` files and the
seed CSVs; other CSVs and the checkpoints stay local.
 
## Repository layout
 
```text
data/
  data_loading.py       Loads the processed CSVs (features + six label columns)
  preprocessing.py      FT-Transformer input preprocessing (fit on training only)
models/
  MLP.py                Earlier fully connected classifier (not used by train.py)
notebooks/
  01–07_*.ipynb         Data exploration and target selection
  fttransformer.ipynb, text_transformer.ipynb, fusion.ipynb, fusion_cross_attention.ipynb
scripts/
  run_baselines.py      RQ1: LogReg, Random Forest, XGBoost
  run_text.py           RQ2: coded fields + TF-IDF of the report text
  run_importance.py     RQ3: permutation importance of the coded fields
  compare_encoders.py   Frozen text encoder comparison
utilis/
  loss.py               Binary cross-entropy for six outputs (train.py --loss focal uses focal loss)
  metrics.py            Cutoff selection and test scoring shared by every model
  results.py            Result folders and summary.md
eval.py                 Loss, probabilities and per-event AP for the FT-Transformer
train.py                FT-Transformer training, early stopping, checkpoints and test scoring
preprocessing_data.py   Features, labels, split and report text
```