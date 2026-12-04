# RQ3: Which structured features are most informative for classifying the six
# recorded event categories?

# Permutation importance: shuffle one field (or a whole group of fields) in the
# test set and measure how much Average Precision (AP) drops.
# A big drop means the model relies on that field.

# Uses XGBoost (best mean AP in RQ1) with the same features, split, scaling
# and tuning as scripts/run_baselines.py. Three levels:
#   group     Human factors, Personnel, Environment, Operations (the four groups in RQ1)
#   subgroup  one question on the form, e.g. "Person HumanFactors" or "Train / Equipment Location"
#   field     one coded field, e.g. "Person HumanFactors / Fatigue"

# Saves results/rq3_importance/: importance.csv (averaged over the seeds),
# importance_by_seed.csv and summary.md.
# Results are never overwritten: a later run writes to rq3_importance_2/, ...

# Full run (~1 minute per seed on CPU):
# python scripts/run_importance.py
# Quicker, a bit noisier:
# python scripts/run_importance.py --repeats 2
# Three training seeds (the split stays the same):
# python scripts/run_importance.py --seeds 42 43 44

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing_data import NOTEBOOK_DIR, build_features, make_labels, make_split, narrative_text
from run_baselines import SEED, make_model, param_grid, scale_inputs
from utilis.results import RESULTS_DIR, markdown_table, new_results_dir


# Which of the four RQ1 groups a field belongs to.
def feature_group(name):
    if name.startswith("Person HumanFactors"):
        return "Human factors"
    if name.startswith("Person"):
        return "Personnel"
    if name.startswith(("Environment", "Time")):
        return "Environment"
    return "Operations"


# The question (subgroup) a field belongs to: "Train / Equipment <question>" or "Person <question>".
# Ex: "Train / Equipment TrainActivity / Passenger Boarding / Disembarking" -> "Train / Equipment TrainActivity"
def question(name):
    parts = name.split(" / ")
    return " / ".join(parts[:2]) if parts[0] == "Train" and len(parts) >= 2 else parts[0]


# Shorter names for the summary, e.g.
# "Person Location Of Person / Passenger Station" -> "Location Of Person: Passenger Station"
# "Train / Equipment TrainActivity / Enroute"     -> "TrainActivity: Enroute"
def short_name(name):
    q = question(name)
    answer = name[len(q):].lstrip(" /")
    short_q = q.replace("Train / Equipment ", "").replace("Person ", "").replace("Environment ", "").replace("Time ", "")
    return f"{short_q}: {answer}" if answer else short_q


# Fit XGBoost for one event, picking the setting with the best validation AP (same as RQ1).
def fit_best(X, y, tr, va, seed=SEED):
    pos_weight = (y[tr] == 0).sum() / max(1, y[tr].sum())
    best = None
    for p in param_grid("XGBoost", pos_weight):
        m = make_model("XGBoost", p, seed).fit(X[tr], y[tr])
        ap = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or ap > best[0]:
            best = (ap, m)
    return best[1]


# How much test AP drops when the given columns are shuffled.
# All columns of a group are shuffled with the same row order, so they stay
# consistent with each other but lose their link to the answer.
def ap_drop(model, X_te, y_te, cols, base_ap, repeats, rng):
    drops = []
    for _ in range(repeats):
        Xp = X_te.copy()
        Xp[:, cols] = X_te[rng.permutation(len(X_te))][:, cols]
        drops.append(base_ap - average_precision_score(y_te, model.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops)), float(np.std(drops))


def main():
    ap = argparse.ArgumentParser(description="RQ3: permutation importance of the coded fields")
    ap.add_argument("--repeats", type=int, default=5, help="how many times to shuffle each field")
    ap.add_argument("--seeds", nargs="+", type=int, default=[SEED],
                    help="Training seeds, e.g. --seeds 42 43 44. The split always uses seed 42; results are averaged over the seeds.")
    ap.add_argument("--experiment", default="rq3_importance",
                    help="Results go to results/<name>/, or a new numbered folder if that one has results.")
    a = ap.parse_args()

    raw = (NOTEBOOK_DIR / os.getenv("DATA_PATH")).resolve()
    print(f"Reading {raw}")
    df = pd.read_csv(raw, low_memory=False)
    df.columns = [" ".join(str(c).split()) for c in df.columns]

    # Same answers, features, split, blank filling and scaling as RQ1.
    Y = make_labels(df)
    X = build_features(df)
    tr, va, te = make_split(Y, narrative_text(df))
    names = X.columns.tolist()
    X = scale_inputs(X, tr)
    print(f"{len(df):,} reports, {X.shape[1]} features, split {len(tr):,} / {len(va):,} / {len(te):,}")

    # Column numbers of every group, subgroup and field.
    group = {n: feature_group(n) for n in names}
    subgroup = {n: question(n) for n in names}
    levels = {
        "group": {g: [i for i, n in enumerate(names) if group[n] == g] for g in dict.fromkeys(group.values())},
        "subgroup": {s: [i for i, n in enumerate(names) if subgroup[n] == s] for s in dict.fromkeys(subgroup.values())},
        "field": {n: [i] for i, n in enumerate(names)},
    }

    # One XGBoost model per event and seed; shuffle every group, subgroup and field.
    rows = []
    for seed in a.seeds:
        for label in Y.columns:
            start = time.time()
            rng = np.random.RandomState(seed)
            y = Y[label].values
            model = fit_best(X, y, tr, va, seed)
            X_te, y_te = X[te], y[te]
            base_ap = average_precision_score(y_te, model.predict_proba(X_te)[:, 1])

            for level, items in levels.items():
                for name, cols in items.items():
                    mean, std = ap_drop(model, X_te, y_te, cols, base_ap, a.repeats, rng)
                    rows.append(dict(seed=seed, level=level, label=label, name=name, group=group[names[cols[0]]],
                                     n_features=len(cols), base_ap=base_ap, ap_drop=mean, ap_drop_sd=std))
            print(f"seed {seed}  {label:20s} test AP {base_ap:.3f}   ({time.time() - start:.0f}s)")

    # Average over the seeds.
    by_seed = pd.DataFrame(rows)
    r = (by_seed.groupby(["level", "label", "name", "group", "n_features"], as_index=False, sort=False)
         [["base_ap", "ap_drop", "ap_drop_sd"]].mean())

    # Average over the six events, for one overall ranking.
    avg = (r.groupby(["level", "name", "group", "n_features"], as_index=False, sort=False)
           [["base_ap", "ap_drop", "ap_drop_sd"]].mean().assign(label="Average"))
    r = pd.concat([r, avg], ignore_index=True)

    out = new_results_dir(a.experiment, RESULTS_DIR)
    r.to_csv(out / "importance.csv", index=False)
    by_seed.to_csv(out / "importance_by_seed.csv", index=False)
    (out / "summary.md").write_text(summary(r, a.repeats, list(Y.columns), a.seeds), encoding="utf-8")

    show = r[r.label == "Average"]
    print("\nAP drop by group (average over the six events):")
    print(show[show.level == "group"].sort_values("ap_drop", ascending=False)[["name", "n_features", "ap_drop"]]
          .round(3).to_string(index=False))
    print("\nTop 10 fields (average over the six events):")
    print(show[show.level == "field"].sort_values("ap_drop", ascending=False).head(10)[["name", "group", "ap_drop"]]
          .round(3).to_string(index=False))
    print(f"\nSaved {out}")
    print(f"Summary to share: {out / 'summary.md'}")


# The short summary.md that git keeps.
def summary(r, repeats, events, seeds):
    avg = r[r.label == "Average"]

    def table(level, n):
        t = avg[avg.level == level].sort_values("ap_drop", ascending=False).head(n)
        t = t.assign(Name=[short_name(x) if level != "group" else x for x in t.name])
        cols = {"Name": "Name", "group": "Group", "n_features": "Fields", "ap_drop": "AP drop"}
        t = t[list(cols)].rename(columns=cols).set_index("Name")
        if level == "group":
            t = t.drop(columns="Group")
        if level == "field":
            t = t.drop(columns="Fields")
        return markdown_table(t)

    # Each group's AP drop for every event.
    per_event = (r[(r.level == "group") & (r.label != "Average")]
                 .pivot(index="label", columns="name", values="ap_drop").reindex(events).rename_axis("Event"))

    # The single most important field for each event.
    fields = r[(r.level == "field") & (r.label != "Average")]
    top = fields.loc[fields.groupby("label").ap_drop.idxmax()].set_index("label").reindex(events)
    top = pd.DataFrame({"Most important field": [short_name(n) for n in top.name],
                        "AP drop": top.ap_drop.values, "Test AP": top.base_ap.values},
                       index=pd.Index(events, name="Event"))

    parts = [
        "# rq3_importance: which coded fields matter most",
        "",
        "- XGBoost on the 249 coded fields, tuned per event on validation (same as RQ1).",
        f"- Seeds {', '.join(map(str, seeds))}; numbers are the average over the seeds. The split always uses seed 42.",
        f"- Each field, question (subgroup) or group is shuffled {repeats} times in the test set; "
        "the table shows how much test AP drops on average. Bigger = more important.",
        "- Groups are shuffled as a whole, so a group's drop can be larger than the sum of its fields "
        "(fields in a group can stand in for each other).",
        "",
        "## AP drop by group (average over the six events)", "", table("group", 4),
        "",
        "## AP drop by group, per event", "", markdown_table(per_event),
        "",
        "## Top 10 questions (subgroups)", "", table("subgroup", 10),
        "",
        "## Top 15 fields", "", table("field", 15),
        "",
        "## Most important field per event", "", markdown_table(top),
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    main()