from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from utilis.results import RESULTS_DIR, markdown_table

# 5-fold cross-validation shared by the four notebooks, so every model sees the same folds.
N_FOLDS = 5


def drop_duplicate_narratives(df, text, path=RESULTS_DIR / "cv_dropped_acn.csv"):
    """Drop reports whose narrative repeats an earlier report (the first one is kept).

    Returns the remaining reports and their narratives, renumbered from 0.
    The ACNs of the dropped reports are saved to results/cv_dropped_acn.csv.
    """
    repeated = text.duplicated(keep="first").to_numpy()
    pd.DataFrame({"ACN": df["ACN"].to_numpy()[repeated]}).to_csv(path, index=False)
    print("Dropped duplicate narratives:", int(repeated.sum()))
    return df[~repeated].reset_index(drop=True), text[~repeated].reset_index(drop=True)


def event_combination(Y):
    """Each report's events as one code. Combinations with fewer than 30 reports are grouped as "rare"."""
    key = pd.DataFrame(Y).astype(int).astype(str).agg("".join, axis=1)
    return key.where(key.map(key.value_counts()) >= 30, "rare").to_numpy()


def test_folds(Y, seed=42):
    """For every report, the fold (0 to 4) in which it is a test report."""
    key = event_combination(Y)
    fold = np.zeros(len(key), dtype=int)
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(splitter.split(key, key)):
        fold[test] = k
    return fold


def make_fold(Y, fold, seed=42, validation_share=0.15):
    """Training, validation and test rows of one fold.

    The test rows are that fold (20% of the reports). The other reports are split into
    training and validation the same way (stratified by event combination, same seed);
    validation is 15% of all reports, so training is 65%.
    """
    key = event_combination(Y)
    folds = test_folds(Y, seed)
    test = np.where(folds == fold)[0]
    rest = np.where(folds != fold)[0]
    train, val = train_test_split(rest, test_size=round(validation_share * len(key)),
                                  stratify=key[rest], random_state=seed)
    return np.sort(train), np.sort(val), test


def cv_summary(model, root=RESULTS_DIR):
    """Mean and SD over the folds of one model: mean AP, macro F1 and AP per event.

    Reads results/cv/<model>/fold_<k>/seed_42.csv, prints the table and saves it to
    results/cv/<model>/summary.md.
    """
    folder = Path(root) / "cv" / model
    done = [k for k in range(N_FOLDS) if (folder / f"fold_{k}" / "seed_42.csv").is_file()]
    rows = {}
    for k in done:
        table = pd.read_csv(folder / f"fold_{k}" / "seed_42.csv")
        rows[f"Fold {k}"] = {"Mean AP": table["ap"].mean(), "Macro F1": table["f1"].mean(),
                             **{f"AP {label}": ap for label, ap in zip(table["label"], table["ap"])}}
    per_fold = pd.DataFrame(rows).T
    summary = pd.DataFrame({"Mean": per_fold.mean(), "SD": per_fold.std(ddof=1)})
    summary["Mean ± SD"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(summary["Mean"], summary["SD"])]

    print(f"{model}: {len(done)} of {N_FOLDS} folds done")
    print(per_fold.round(3).to_string())
    print()
    print(summary[["Mean ± SD"]].to_string())

    text = "\n".join([
        f"# cv/{model}: {N_FOLDS}-fold cross-validation", "",
        f"- {len(done)} of {N_FOLDS} folds done. Test scores of each fold; cutoffs picked on that fold's validation part.",
        "- SD is the sample standard deviation over the folds.", "",
        "## Mean and SD over the folds", "", markdown_table(summary[["Mean ± SD"]].rename_axis("Measure")), "",
        "## Each fold", "", markdown_table(per_fold.rename_axis("Fold")), "",
    ])
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print("\nSummary to share:", folder / "summary.md")
    return summary
