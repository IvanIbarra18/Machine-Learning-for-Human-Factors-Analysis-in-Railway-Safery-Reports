# Add code to preprocess data

# Use this file as a single time preprocessing script

# Store proocessed dataset in datasets/processed

# Store processed csvs in the form of datasets/processed/ A_training.csv, A_validation.csv, A_test.csv
# Each CSV holds the input features plus one "label: <event>" column for each of the six events.

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.model_selection import train_test_split

from data.data_loading import LABEL_PREFIX

ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "src"

# Load the .env file
ENV_FILE = NOTEBOOK_DIR / ".env" if (NOTEBOOK_DIR / ".env").is_file() else find_dotenv()
if not ENV_FILE:
    raise FileNotFoundError("No .env found in the repo root or src/.")
load_dotenv(ENV_FILE)

# The six event categories we want to predict.
# A report has the event if that column is True, and not if it is blank.
TARGETS = {
    "Station Ops":         "Events Anomaly / Operating Cab / Car Event - Station Operations",
    "Speed - MAS":         "Events Anomaly / Speed Deviation - Maximum Authorized Speed",
    "Emerg/Penalty Brake": "Events Anomaly / Braking Event - Emergency / Penalty Brake Application",
    "Mechanical (less)":   "Events Anomaly / Mechanical - Less Severe",
    "Signal - OBCS":       "Events Anomaly / Signal Events - On Board Control System",
    "Speed - TSR":         "Events Anomaly / Speed Deviation - Temporary Speed Restriction",
}

# Columns that are never used as model inputs (NEVER GIVEN TO THE MODEL): IDs, dates, free text, and anything that records the event itself or its outcome.
EXCLUDE_PREFIX = ("ACN", "Report Classification", "Time Date", "Person Narrative",
                  "Person Callback", "Person C3RS Report Number", "Person TrainReference",
                  "Component", "Events", "Assessments", "Synopsis")

# Train fields that directly restate one of our targets (data leakage), so they are removed too.
LEAKAGE = ("EmergencyBrakesApplied", "PenaltyBrakesApplied", "SpeedRestriction",
           "TypeOfTemporaryRestriction")

# Column groups we DO use as inputs.
INPUT_PREFIX = ("Time", "Environment", "Person", "Train")

# Experience is stored as ranges. We turn each range into a single number (the midpoint, or 35 for "31+").
EXP_BINS = {"0-2": 1, "3-5": 4, "6-10": 8, "11-20": 15, "21-30": 25, "31+": 35}

# Columns that hold numbers (counts, hours, years) instead of True/blank checkboxes.
NUMERIC = ("Experience / Total", "Experience / In Craft", "Crew Size", "WorkGroupSize",
           "Hours Into Shift", "Visibility / Visibility", "Total Head End Locomotives",
           "Number Of Cars", "Number In Service")

# Checkbox columns are True when selected and blank otherwise. 
def selected(x):
    return x is True or x == "True" or (isinstance(x, str) and x not in ("False", ""))

# Turns a column of mixed number formats into plain numbers.
# "3-5"    -> 4      (experience range)
# ="3-5"   -> 4      (same range, as the raw CSV stores it so Excel does not read it as a date)
# "31+"    -> 35     (experience range)
# "2:45"   -> 2.75   (2 hours 45 minutes)
# "7"      -> 7      (normal number)
# blank    -> NaN    (missing)
def to_number(series):
    v = series.astype("string").str.strip()

    # Unwrap the Excel text wrapper: ="6-10" -> 6-10
    v = v.str.replace(r'^="(.*)"$', r"\1", regex=True)

    # Try 1: Is it an experience range? 
    # If so, replace it with the midpoint.
    ranges = v.map(EXP_BINS)

    # Try 2: Is it a time in hours:minutes?
    # If so, convert to decimal hours.
    hm = v.str.extract(r"^(\d+):(\d{2})$").astype(float)
    hours_minutes = hm[0] + hm[1] / 60

    # Try 3: Is it a plain number (with an optional + sign)?
    # If so, convert to float.
    plain = pd.to_numeric(v.str.replace("+", "", regex=False), errors="coerce")

    # Use the first successful conversion, in order: ranges, hours:minutes, plain number.
    return ranges.astype(float).fillna(hours_minutes).fillna(plain).astype("float64")

# Build the table the model learns from. 
# Each row is a report, each column is a feature. The label column is added later.
# Many fields repeat once per person in the report.
# We combine each group into a single column.
def build_features(df):

    # Keep ONLY input columns and drop excluded & leakage columns.
    cols = [c for c in df.columns if c.startswith(INPUT_PREFIX)
            and not c.startswith(EXCLUDE_PREFIX) and not any(k in c for k in LEAKAGE)]

    # Strip the trailing person number to get each field's base name.
    # Ex: "Person HumanFactors / Fatigue 2" -> "Person HumanFactors / Fatigue"
    base = {c: c if c.startswith("Time") else re.sub(r"\s+\d+$", "", c) for c in cols}

    feats = {}

    # Go through each field one time, combining the per-person copies into a single column.
    for b in dict.fromkeys(base.values()): 
        slot = [c for c in cols if base[c] == b]
        # Person 1's copy (who wrote the report).
        first = df[slot[0]]

        if any(k in b for k in NUMERIC):
            feats[b] = to_number(first)

            # A field with values where none can be read would be dropped below as "constant".
            # Stop instead, so an unexpected format is noticed.
            if first.notna().any() and feats[b].isna().all():
                raise ValueError(f"No value in {slot[0]!r} could be read as a number.")

            if "Visibility" in b:
                feats[b] = np.log1p(feats[b].clip(lower=0))
        else:
            # 1 if ANY person in the report has it selected, else 0.
            feats[b] = df[slot].map(selected).any(axis=1).astype(int)

    X = pd.DataFrame(feats)

    # Drop columns that have the same value in every report.
    return X.loc[:, X.nunique(dropna=True) > 1]


# The answers: one 0/1 column per event type (1 = event happened, 0 = not).
def make_labels(df):
    return pd.DataFrame({k: df[v].notna().astype(int) for k, v in TARGETS.items()})


# Placeholder notes that are not a real narrative, e.g. "[Person 2 added to supplement the record.]"
NARRATIVE_PLACEHOLDER = re.compile(
    r"\[?(?:(?:second|third) person|person \d+)(?: reference)? added to supplement the records?\.?\]?\.?", re.I)


# One clean text per report
def report_text(df, kind):
    #   kind="Narrative": the reporters' own accounts (placeholder notes removed)
    #   kind="Callback":  the analysts' follow-up interviews ("Unable to contact..." removed)
    #   kind="Synopsis":  the analyst's short summary

    if kind == "Synopsis":
        return df["Synopsis"].astype("string").fillna("").str.strip()

    cols = [c for c in df.columns if c.startswith(f"Person {kind} / ")]
    parts = df[cols].astype("string").fillna("").apply(lambda s: s.str.strip())
    if kind == "Narrative":
        parts = parts.apply(lambda s: s.mask(s.str.fullmatch(NARRATIVE_PLACEHOLDER, na=False), ""))
    if kind == "Callback":
        parts = parts.apply(lambda s: s.mask(s.str.lower().str.startswith("unable to contact"), ""))

    return parts.apply(lambda row: " ".join(t for t in row if t), axis=1)

# All of a report's narratives joined into one text.
# Only used to keep duplicate reports together when splitting.
def narrative_text(df):
    cols = [c for c in df.columns if c.startswith("Person Narrative / ")]
    return (df[cols].astype("string").fillna("")
            .apply(lambda s: s.str.strip()).agg(" ".join, axis=1).str.strip())

# Split the reports: 70% training, 15% validation, 15% test.
# Both preprocessing_data.py and run_baselines.py use this, so every model is trained and tested on exactly the same reports.
def make_split(Y, narrative, seed=42):
    # Give every unique narrative a group number.
    grp = narrative.factorize()[0]

    # Describe each report's events as a code.
    # Very rare codes are grouped as "rare" so the split doesn't fail on them.
    key = Y.astype(str).agg("".join, axis=1)
    key = key.where(key.map(key.value_counts()) >= 30, "rare")

    # Split the groups (NOT single reports).
    g = pd.DataFrame({"g": grp, "k": key}).drop_duplicates("g")
    g_tr, g_rest = train_test_split(g, test_size=0.30, stratify=g.k, random_state=seed)
    g_va, g_te = train_test_split(g_rest, test_size=0.50, stratify=g_rest.k, random_state=seed)

    # Turn the chosen groups back into row numbers.
    rows = lambda part: np.where(np.isin(grp, part.g.values))[0]
    return rows(g_tr), rows(g_va), rows(g_te)

def main():
    #   --raw     the CSV file (default: DATA_PATH from .env)
    #   --out     where to save the three output files
    ap = argparse.ArgumentParser(description="Prepare the C3RS data for train.py")
    ap.add_argument("--raw", default=os.getenv("DATA_PATH"),
                    help="Raw CSV (default: DATA_PATH from .env, relative to src/)")
    ap.add_argument("--out", default="datasets/processed/A",
                    help="Output folder, relative to the repo root")
    a = ap.parse_args()
    if not a.raw:
        ap.error(f"DATA_PATH is not set in {ENV_FILE}. Add DATA_PATH=... or pass --raw.")

    raw = (NOTEBOOK_DIR / a.raw).resolve()
    out = ROOT / a.out
    if not raw.is_file():
        raise FileNotFoundError(f"Raw CSV not found: {raw}  (DATA_PATH={a.raw!r}, read from {NOTEBOOK_DIR})")

    # Read CSV and clean up column names (remove extra spaces).
    print(f"Reading {raw}")
    df = pd.read_csv(raw, low_memory=False)
    df.columns = [" ".join(str(c).split()) for c in df.columns]

    # Build the input table.
    # Add one answer column per event, named "label: <event>": 1 = event happened, 0 = not.
    X = build_features(df)
    X.columns = [c.lower() for c in X.columns]
    n_features = X.shape[1]
    Y = make_labels(df)
    for event in Y.columns:
        X[LABEL_PREFIX + event] = Y[event]

    # Split the reports the same way run_baselines.py does
    # so the neural network and the RQ1 models use the same training/validation/test reports.
    tr, va, te = make_split(Y, narrative_text(df))
    train, val, test = X.iloc[tr], X.iloc[va], X.iloc[te]

    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("training", train), ("validation", val), ("test", test)]:
        part.to_csv(out / f"A_{name}.csv", index=False)
        print(f"{out / f'A_{name}.csv'}: {len(part):,} rows, {n_features} features, {Y.shape[1]} labels")
        for event in Y.columns:
            print(f"    {event:22s} yes in {part[LABEL_PREFIX + event].mean():.1%}")


if __name__ == "__main__":
    main()