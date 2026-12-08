import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RQ1_DIRS = RESULTS / "tabular_only"
RQ2_CSV = RESULTS / "rq2_per_label.csv"
RQ3_CSV = RESULTS / "rq3_importance" / "importance.csv"
SEEDS_DIR = RESULTS / "seeds"

F1_COLOR, AP_COLOR = "#4C72B0", "#DD8452"
MODEL_NAMES = {"LogReg": "Logistic Regression", "RandomForest": "Random Forest", "XGBoost": "XGBoost"}

# Small fonts so the charts match the caption size in a two-column paper.
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})


# Average the six events inside each seed, then take mean and population SD over the seeds.
def seed_stats(r, keys):
    per_seed = r.groupby(keys + ["seed"], sort=False)[["f1", "ap"]].mean().reset_index()
    out = per_seed.groupby(keys, sort=False).agg(f1=("f1", "mean"), f1_sd=("f1", lambda x: x.std(ddof=0)),
                                                ap=("ap", "mean"), ap_sd=("ap", lambda x: x.std(ddof=0)))
    return out.reset_index()


# The newest RQ1 baselines folder that has all three models, with every seed file in it.
def rq1_rows():
    folders = sorted({f.parent for f in RQ1_DIRS.glob("baselines*/seed_*.csv")},
                     key=lambda d: max(f.stat().st_mtime for f in d.glob("seed_*.csv")), reverse=True)
    for d in folders:
        r = pd.concat([pd.read_csv(f) for f in sorted(d.glob("seed_*.csv"))], ignore_index=True)
        if set(MODEL_NAMES) <= set(r["model"]):
            return r[r["setting"] == "Structured"]
    raise FileNotFoundError("No baselines*/seed_*.csv with all three models in results/tabular_only/")


# A neural experiment's seed files, with the seed number taken from the file name.
def neural_rows(folder):
    files = sorted((SEEDS_DIR / folder).glob("seed_*.csv"))
    if not files:
        raise FileNotFoundError(f"No seed files in results/seeds/{folder}/")
    return pd.concat([pd.read_csv(f).assign(seed=int(f.stem.split("_")[1])) for f in files], ignore_index=True)


# Bars for macro-F1 and mean AP side by side, one pair per model, with SD error bars.
def paired_bars(stats, names, path, width=3.45, height=2.4, horizontal=False):
    fig, ax = plt.subplots(figsize=(width, height))
    pos = np.arange(len(stats))
    w = 0.38
    bar = ax.barh if horizontal else ax.bar
    err = "xerr" if horizontal else "yerr"
    # F1 comes first: on top in horizontal charts, on the left in vertical ones.
    first = w / 2 if horizontal else -w / 2
    if horizontal:
        pos = pos[::-1]
    bar(pos + first, stats["f1"], w, **{err: stats["f1_sd"]}, color=F1_COLOR, capsize=2,
        error_kw={"lw": 0.8}, label="Macro-F1")
    bar(pos - first, stats["ap"], w, **{err: stats["ap_sd"]}, color=AP_COLOR, capsize=2,
        error_kw={"lw": 0.8}, label="Mean AP")
    label = "Score (0 to 1, unitless)"
    if horizontal:
        ax.set_yticks(pos, names)
        ax.set_xlim(0, 1)
        ax.set_xlabel(label)
    else:
        ax.set_xticks(pos, names)
        ax.set_ylim(0, 1)
        ax.set_ylabel(label)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def rq1_figure(out):
    stats = seed_stats(rq1_rows(), ["model"])
    stats = stats.set_index("model").loc[list(MODEL_NAMES)].reset_index()
    ft = seed_stats(neural_rows("tabular_only"), ["setting"]).assign(model="FT-Transformer")
    stats = pd.concat([stats, ft[stats.columns]], ignore_index=True)
    names = ["Logistic\nRegression", "Random\nForest", "XGBoost", "FT-\nTransformer"]
    paired_bars(stats, names, out / "report_rq1_tabular.png")


def rq2_figure(out):
    r = pd.read_csv(RQ2_CSV)
    stats = seed_stats(r[r["subset"] == "All reports"], ["setting", "model"])
    order = [("Structured", "LogReg"), ("Structured", "XGBoost"),
             ("Structured + Narrative", "LogReg"), ("Structured + Narrative", "XGBoost"),
             ("Structured + Synopsis", "LogReg"), ("Structured + Synopsis", "XGBoost")]
    stats = stats.set_index(["setting", "model"]).loc[order].reset_index()
    names = ["Fields: LogReg", "Fields: XGBoost", "+ Narrative: LogReg", "+ Narrative: XGBoost",
             "+ Synopsis: LogReg", "+ Synopsis: XGBoost"]
    for folder, name in [("text_only", "Narrative: BERT"), ("fusion_frozen", "Frozen fusion"),
                         ("fusion_cross_attention", "Cross-attention fusion")]:
        neural = seed_stats(neural_rows(folder), ["setting"]).drop(columns="setting")
        stats = pd.concat([stats, neural], ignore_index=True)
        names.append(name)
    paired_bars(stats, names, out / "report_rq2_text_fusion.png", height=3.2, horizontal=True)


def rq2_callback_figure(out):
    r = pd.read_csv(RQ2_CSV)
    stats = seed_stats(r[r["subset"] == "Callback subset"], ["setting", "model"])
    order = [("Structured", "LogReg"), ("Structured", "XGBoost"),
             ("Structured + Narrative", "LogReg"), ("Structured + Narrative", "XGBoost"),
             ("Structured + Narrative + Callback", "LogReg"), ("Structured + Narrative + Callback", "XGBoost")]
    stats = stats.set_index(["setting", "model"]).loc[order].reset_index()
    names = ["Fields: LogReg", "Fields: XGBoost", "+ Narrative: LogReg", "+ Narrative: XGBoost",
             "+ Narr. + Callback: LogReg", "+ Narr. + Callback: XGBoost"]
    paired_bars(stats, names, out / "report_rq2_callback.png", height=2.6, horizontal=True)


# One bar per feature group: the test AP drop averaged over the six events and the seeds.
def rq3_figure(out):
    r = pd.read_csv(RQ3_CSV)
    g = r[(r["level"] == "group") & (r["label"] == "Average")].sort_values("ap_drop")
    fig, ax = plt.subplots(figsize=(3.45, 1.8))
    ax.barh([f"{n} ({k} fields)" for n, k in zip(g["name"], g["n_features"])], g["ap_drop"], color=F1_COLOR)
    for y, v in enumerate(g["ap_drop"]):
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlim(0, g["ap_drop"].max() * 1.2)
    ax.set_xlabel("Mean drop in test AP when the group is shuffled (unitless)")
    path = out / "report_rq3_importance.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Make the four result charts for the final report.")
    p.add_argument("--out", default="figures", help="folder for the PNG files (default: figures/)")
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    rq1_figure(out)
    rq2_figure(out)
    rq2_callback_figure(out)
    rq3_figure(out)