# RQ2: Does adding report text help, compared with the coded fields alone?
# Uses the same 249 coded fields, the same split and the same tuning as RQ1,
# and adds TF-IDF word features from the report text.

# Settings compared (all on the same test reports):
# Structured                 coded fields only (same as RQ1)
# Structured + Narrative     + the reporters' own words  <- main question
# Structured + Synopsis      + the analyst's summary     (upper bound: it often names the event)

# On the callback subset (reports that have a real narrative AND a follow-up interview):
# Structured, Structured + Narrative, Structured + Narrative + Callback

# Saves results/rq2_per_label.csv (one row per seed, setting, model and event).

# One model, quick test:
# python scripts/run_text.py --models LogReg
# python scripts/run_text.py --models RandomForest
# python scripts/run_text.py --models XGBoost
# Three training seeds (the split stays the same):
# python scripts/run_text.py --seeds 42 43 44

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler

# preprocessing_data.py is one folder up; run_baselines.py is in this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing_data import (NOTEBOOK_DIR, ROOT, build_features,  # noqa: E402  # isort: skip
                                make_labels, make_split, narrative_text, report_text)
from run_baselines import MODELS, SEED, evaluate  # noqa: E402  # isort: skip


# Turn text into word scores. Fit only on the training reports.
#   ngram_range=(1, 2): single words and pairs of words ("penalty brake")
#   min_df=3:           ignore words used in fewer than 3 reports
#   max_features=5000:  keep the 5,000 most common words/pairs
#   sublinear_tf:       a word used 10 times doesn't count 10x more than once
def tfidf(text, tr):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000,
                          sublinear_tf=True, stop_words="english")
    vec.fit(text.iloc[tr])
    return vec.transform(text).astype(np.float32)


# Put the coded fields and the text features side by side.
# LogReg works with a sparse matrix. XGBoost gets a dense one, because it
# treats the empty cells of a sparse matrix as "missing", which changes results.
def combine(X_struct, text_blocks, model):
    M = sparse.hstack([sparse.csr_matrix(X_struct)] + text_blocks).tocsr()
    return M if model == "LogReg" else M.toarray()


def main():
    ap = argparse.ArgumentParser(description="RQ2: coded fields vs coded fields + report text")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=["LogReg", "XGBoost"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[SEED],
                    help="Training seeds, e.g. --seeds 42 43 44. The split always uses seed 42.")
    a = ap.parse_args()

    raw = (NOTEBOOK_DIR / os.getenv("DATA_PATH")).resolve()
    print(f"Reading {raw}")
    df = pd.read_csv(raw, low_memory=False)
    df.columns = [" ".join(str(c).split()) for c in df.columns]

    # Same answers, coded fields and split as RQ1.
    Y = make_labels(df)
    X = build_features(df)
    tr, va, te = make_split(Y, narrative_text(df))
    X = X.fillna(X.iloc[tr].median())
    X = MaxAbsScaler().fit(X.iloc[tr]).transform(X).astype(np.float32)

    # The three kinds of report text.
    narrative = report_text(df, "Narrative")
    synopsis = report_text(df, "Synopsis")
    callback = report_text(df, "Callback")

    # Word scores for each text, fit on the training reports only.
    T_narr = tfidf(narrative, tr)
    T_syn = tfidf(synopsis, tr)

    # Callback subset: reports with a real narrative and a real callback.
    # It keeps the same split, so test reports stay test reports.
    has_cb = ((narrative != "") & (callback != "")).values
    tr_cb, va_cb, te_cb = tr[has_cb[tr]], va[has_cb[va]], te[has_cb[te]]
    T_cb = tfidf(callback, tr_cb)
    print(f"{len(df):,} reports, {X.shape[1]} coded fields, split {len(tr):,} / {len(va):,} / {len(te):,}")
    print(f"Callback subset: {has_cb.sum():,} reports, split {len(tr_cb):,} / {len(va_cb):,} / {len(te_cb):,}")

    # (subset name, setting name, text blocks to add, which rows)
    runs = [
        ("All reports", "Structured", [], (tr, va, te)),
        ("All reports", "Structured + Narrative", [T_narr], (tr, va, te)),
        ("All reports", "Structured + Synopsis", [T_syn], (tr, va, te)),
        ("Callback subset", "Structured", [], (tr_cb, va_cb, te_cb)),
        ("Callback subset", "Structured + Narrative", [T_narr], (tr_cb, va_cb, te_cb)),
        ("Callback subset", "Structured + Narrative + Callback", [T_narr, T_cb], (tr_cb, va_cb, te_cb)),
    ]

    # Every setting and model, once per training seed.
    results = []
    for seed in a.seeds:
        for subset, setting, blocks, (r_tr, r_va, r_te) in runs:
            for name in a.models:
                start = time.time()
                M = combine(X, blocks, name)
                r = evaluate(name, Y, M, r_tr, r_va, r_te, seed)
                r["setting"] = setting
                r.insert(0, "subset", subset)
                results.append(r)
                print(f"seed {seed}  {subset:15s} {setting:34s} {name:8s} average F1 {r.f1.mean():.3f}   "
                      f"mean AP {r.ap.mean():.3f}   ({time.time() - start:.0f}s)")

    # Average over the seeds.
    if len(a.seeds) > 1:
        all_runs = pd.concat(results, ignore_index=True)
        per_seed = all_runs.groupby(["subset", "setting", "model", "seed"], sort=False)[["f1", "ap"]].mean()
        by_setting = per_seed.groupby(level=["subset", "setting", "model"], sort=False)
        mean, sd = by_setting.mean(), by_setting.std(ddof=0)
        print("\nAverage over seeds " + ", ".join(map(str, a.seeds)) + " (mean +/- SD):")
        for (subset, setting, name), m in mean.iterrows():
            s = sd.loc[(subset, setting, name)]
            print(f"{subset:15s} {setting:34s} {name:8s} average F1 {m.f1:.3f} +/- {s.f1:.3f}   "
                  f"mean AP {m.ap:.3f} +/- {s.ap:.3f}")

    out = ROOT / "results" / "rq2_per_label.csv"
    out.parent.mkdir(exist_ok=True)
    pd.concat(results, ignore_index=True).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()