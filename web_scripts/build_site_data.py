import json
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import find_dotenv, load_dotenv

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = ROOT / "src"
SITE_DIR = ROOT / "website"
RESULTS = ROOT / "results"
RQ1_DIRS = RESULTS / "tabular_only"                               # RQ1: scripts/run_baselines.py (baselines*/seed_*.csv)
OLD_RQ1_CSV = RESULTS / "results_per_label.csv"                   # RQ1, older run_baselines.py
RQ2_CSV = RESULTS / "rq2_per_label.csv"                           # RQ2: scripts/run_text.py
RQ3_CSV = RESULTS / "rq3_importance" / "importance.csv"           # RQ3: scripts/run_importance.py
SEEDS_DIR = RESULTS / "seeds"                                     # neural networks: the four notebooks

# The neural network experiments: folder in results/seeds/ -> (name on the website, inputs).
NEURAL = {
    "tabular_only": ("FT-Transformer", "Coded fields"),
    "text_only": ("BERT", "Narrative"),
    "fusion_frozen": ("FT-Transformer + BERT", "Coded fields + narrative"),
    "fusion_cross_attention": ("FT-Transformer + BERT (cross-attention)", "Coded fields + narrative"),
}
PROCESSED_DIR = ROOT / "datasets" / "processed" / "A"

# Load the .env file.
ENV_FILE = NOTEBOOK_DIR / ".env" if (NOTEBOOK_DIR / ".env").is_file() else find_dotenv()
if not ENV_FILE:
    raise FileNotFoundError("No .env found in the repo root or src/.")
load_dotenv(ENV_FILE)
if not os.getenv("DATA_PATH"):
    raise ValueError(f"DATA_PATH is not set in {ENV_FILE}.")
RAW = (NOTEBOOK_DIR / os.getenv("DATA_PATH")).resolve()

# The 6 event types, with the names shown on the website.
TARGETS = {
    "Station operations":           "Events Anomaly / Operating Cab / Car Event - Station Operations",
    "Speed: max authorized":        "Events Anomaly / Speed Deviation - Maximum Authorized Speed",
    "Emergency / penalty brake":    "Events Anomaly / Braking Event - Emergency / Penalty Brake Application",
    "Mechanical, less severe":      "Events Anomaly / Mechanical - Less Severe",
    "Signal: on-board control":     "Events Anomaly / Signal Events - On Board Control System",
    "Speed: temporary restriction": "Events Anomaly / Speed Deviation - Temporary Speed Restriction",
}

RESULT_LABELS = {
    "Station Ops": "Station operations", "Speed - MAS": "Speed: max authorized",
    "Emerg/Penalty Brake": "Emergency / penalty brake", "Mechanical (less)": "Mechanical, less severe",
    "Signal - OBCS": "Signal: on-board control", "Speed - TSR": "Speed: temporary restriction",
}

# Our first target, mentioned on the website to explain why we switched.
SAFETY_CONCERN = "Events Anomaly / Safety Concern"

COUNT_WORDS = ["None of the six", "One", "Two", "Three", "Four", "Five", "Six"]

NARRATIVE_PLACEHOLDER = re.compile(
    r"\[?(?:(?:second|third) person|person \d+)(?: reference)? added to supplement the records?\.?\]?\.?", re.I)

# Find the per-person columns of one kind, in order.
def slots(df, kind):
    pat = re.compile(rf"Person {kind} / {kind} (\d+)")
    return sorted((c for c in df.columns if pat.fullmatch(c)), key=lambda c: int(pat.fullmatch(c).group(1)))


# Get those columns as text w/ blanks as "" and extra spaces removed.
def text_frame(df, kind):
    return df[slots(df, kind)].astype("string").fillna("").apply(lambda s: s.str.strip())


# Count everything the website shows about the data itself.
def data_stats(df):
    n = len(df)
    month = pd.to_datetime(df["Time Date"].astype(str).str.strip(), format="%Y-%m", errors="coerce")

    # Reports per year.
    # If the last year doesn't have all 12 months yet,
    # mark it as "partial" so the website draws it striped.
    years = month.dt.year.value_counts().sort_index()
    last_year = int(years.index.max())
    last_months = month[month.dt.year == last_year].dt.month
    per_year = [{"year": int(y), "reports": int(v),"partial": bool(y == last_year and last_months.nunique() < 12)} for y, v in years.items()]
    partial_note = (f"{last_year} covers {month[month.dt.year == last_year].min():%B}–" f"{month[month.dt.year == last_year].max():%B} only") if per_year[-1]["partial"] else ""

    # Report text.
    narr = text_frame(df, "Narrative")
    narr_ok = narr.ne("") & ~narr.apply(lambda s: s.str.fullmatch(NARRATIVE_PLACEHOLDER, na=False))
    cb = text_frame(df, "Callback")
    cb_ok = cb.ne("") & ~cb.apply(lambda s: s.str.lower().str.startswith("unable to contact"))

    # How many reports have both a real narrative and a real callback.
    callback_reports = int((narr_ok.any(axis=1) & cb_ok.any(axis=1)).sum())

    # Number of words in each report's narratives.
    narrative_words = narr.where(narr_ok, "").agg(" ".join, axis=1).str.split().str.len()

    # The 6 event types as 0/1 columns, and how many of them each report has.
    Y = pd.DataFrame({name: df[col].notna().astype(int) for name, col in TARGETS.items()})
    per_report = Y.sum(axis=1).value_counts().sort_index()

    # Human factors: count reports where ANY person has each factor checked.
    # Skip "Other" because it's not a real factor name.
    hf_cols = [c for c in df.columns if c.startswith("Person HumanFactors /")]
    hf_base = {c: re.sub(r"\s+\d+$", "", c).split(" / ", 1)[1] for c in hf_cols}
    hf = []

    for name in dict.fromkeys(hf_base.values()):
        if name.lower() == "other":
            continue
        cols = [c for c in hf_cols if hf_base[c] == name]
        k = int(df[cols].map(lambda x: x is True or x == "True").any(axis=1).sum())
        hf.append({"name": name.replace("Human - Machine", "Human–machine").capitalize().replace("human–machine", "Human–machine"), "reports": k})

    # Most common first.
    hf.sort(key=lambda d: -d["reports"])

    # Everything the website needs about the data.
    return {
        "reports": n,
        "columns": int(df.shape[1]),
        "first_month": f"{month.min():%B %Y}",
        "last_month": f"{month.max():%B %Y}",
        "median_narrative_words": int(narrative_words[narrative_words > 0].median()),
        "callback_reports": callback_reports,
        "per_year": per_year,
        "partial_year_note": partial_note,
        "safety_concern": int(df[SAFETY_CONCERN].notna().sum()) if SAFETY_CONCERN in df else None,
        "targets": [{"name": k, "reports": int(v)} for k, v in Y.sum().items()],
        "per_report": [{"name": COUNT_WORDS[int(k)], "reports": int(v)} for k, v in per_report.items()],
        "human_factors": hf[:10],   # top 10
    }

# How many reports are in each file from preprocessing_data.py.
def split_stats():
    sizes = {}
    for part in ("training", "validation", "test"):
        f = PROCESSED_DIR / f"A_{part}.csv"
        if f.is_file():
            with open(f, encoding="utf-8") as fh:
                sizes[part] = sum(1 for _ in fh) - 1
    return sizes or None

MODEL_NAMES = {"LogReg": "Logistic Regression", "RandomForest": "Random Forest", "XGBoost": "XGBoost"}

def _order(rows):
    order = list(TARGETS)
    return sorted(rows, key=lambda d: order.index(d["name"]) if d["name"] in order else 99)


# RQ1 results: every model trained on the coded fields only ("Structured").
def rq1_stats(r):
    s = r[r["setting"] == "Structured"]
    if s.empty:
        return None
    models = [m for m in MODEL_NAMES if m in set(s["model"])]

    # For each model: its average scores across the 6 event types,
    # + every score for each event type (for the "Results by model" tables).
    summary = []
    for m in models:
        sm = s[s.model == m]
        summary.append({"key": m, "model": MODEL_NAMES[m],
                        "macro_f1": round(float(sm["f1"].mean()), 3),
                        "map": round(float(sm["ap"].mean()), 3),
                        "precision": round(float(sm["precision"].mean()), 3),
                        "recall": round(float(sm["recall"].mean()), 3),
                        "per_category": _order([{"name": RESULT_LABELS.get(row.label, row.label),
                                                 "precision": round(float(row.precision), 3),
                                                 "recall": round(float(row.recall), 3),
                                                 "f1": round(float(row.f1), 3),
                                                 "ap": round(float(row.ap), 3)}
                                                for row in sm.itertuples()])})

    # For each event type: every model's F1 side by side (for the dot chart).
    per_cat = []
    for label, g in s.groupby("label"):
        row = {"name": RESULT_LABELS.get(label, label)}
        row.update({m: round(float(g[g.model == m]["f1"].iloc[0]), 3) for m in models if (g.model == m).any()})
        per_cat.append(row)

    # Rank the models by average F1.
    ranked = sorted(summary, key=lambda d: -d["macro_f1"])
    best = ranked[0]
    clear_winner = len(ranked) > 1 and best["macro_f1"] - ranked[1]["macro_f1"] >= 0.02
    return {"models": summary, "per_category": _order(per_cat), "best_model": best["model"],
            "best_f1": best["macro_f1"], "best_map": best["map"], "clear_winner": bool(clear_winner),
            "test_reports": int(s["n_test"].iloc[0]) if "n_test" in s else None}

# Average F1 and AP over the six event types.
def _avg(rows):
    return {"macro_f1": round(float(rows["f1"].mean()), 3), "map": round(float(rows["ap"].mean()), 3)}

# One model's F1 for each event type, by website name.
def _f1_by_event(rows):
    return {RESULT_LABELS.get(r.label, r.label): round(float(r.f1), 3) for r in rows.itertuples()}

# Neural network results: the seed CSVs the four notebooks save (in git).
# With several seeds, their scores are averaged.
def neural_stats():
    out = []
    for folder, (name, inputs) in NEURAL.items():
        files = sorted((SEEDS_DIR / folder).glob("seed_*.csv"))
        if not files:
            continue
        r = pd.concat([pd.read_csv(f) for f in files])
        per_event = r.groupby("label", sort=False)[["f1", "ap"]].mean().reset_index()
        out.append({"model": name, "inputs": inputs, "seeds": len(files), **_avg(per_event),
                    "f1_by_event": _f1_by_event(per_event)})
    return out or None


# RQ2 results (scripts/run_text.py): coded fields only vs. coded fields + report text.
# With several seeds, each score is averaged over the seeds.
# Returns nothing until RQ2 has been run, so the website hides that section.
def rq2_stats(neural):
    if not RQ2_CSV.is_file():
        return None
    r = _mean_over_seeds(pd.read_csv(RQ2_CSV), ["subset", "setting", "model", "label"])

    # Average scores for each setting and model, on all reports and on the callback subset.
    table = [{"subset": subset, "setting": setting, "model": MODEL_NAMES.get(model, model),
              "n_test": int(g["n_test"].iloc[0]), **_avg(g)}
             for (subset, setting, model), g in r.groupby(["subset", "setting", "model"], sort=False)]

    # F1 per event type for the dot chart: XGBoost on coded fields, XGBoost + narrative,
    # and the FT-Transformer + BERT fusion model if it has been run.
    a = r[r.subset == "All reports"]
    model = "XGBoost" if "XGBoost" in set(a["model"]) else a["model"].iloc[0]
    structured = _f1_by_event(a[(a.setting == "Structured") & (a.model == model)])
    narrative = _f1_by_event(a[(a.setting == "Structured + Narrative") & (a.model == model)])
    fusion = next((m for m in neural or [] if m["model"] == "FT-Transformer + BERT"), None)
    rows = [{"name": k, "structured": v, "narrative": narrative.get(k),
             "fusion": fusion["f1_by_event"].get(k) if fusion else None} for k, v in structured.items()]
    return {"model": MODEL_NAMES.get(model, model), "table": table, "per_category": _order(rows),
            "macro_structured": round(sum(structured.values()) / len(structured), 2),
            "macro_narrative": round(sum(narrative.values()) / len(narrative), 2),
            "macro_fusion": fusion["macro_f1"] if fusion else None}


# RQ3 results (scripts/run_importance.py): how much test AP drops when fields are shuffled.
def rq3_stats():
    if not RQ3_CSV.is_file():
        return None
    r = pd.read_csv(RQ3_CSV)
    avg = r[r.label == "Average"]
    groups = avg[avg.level == "group"].sort_values("ap_drop", ascending=False)
    fields = avg[avg.level == "field"].sort_values("ap_drop", ascending=False).head(10)

    # The most important field for each event type.
    per_event = r[(r.level == "field") & (r.label != "Average")]
    top = per_event.loc[per_event.groupby("label").ap_drop.idxmax()]

    return {"groups": [{"name": g.name, "fields": int(g.n_features), "ap_drop": round(float(g.ap_drop), 3)}
                       for g in groups.itertuples()],
            "top_fields": [{"name": nice_field(f.name), "group": f.group, "ap_drop": round(float(f.ap_drop), 3)}
                           for f in fields.itertuples()],
            "top_per_event": _order([{"name": RESULT_LABELS.get(t.label, t.label), "field": nice_field(t.name),
                                      "ap_drop": round(float(t.ap_drop), 3)} for t in top.itertuples()])}

# A readable name for a coded field, e.g.
# "Train / Equipment Location / Passenger Station" -> "Location: passenger station"
# "Person HumanFactors / Human - Machine Interface" -> "Human factors: human–machine interface"
def nice_field(name):
    parts = name.split(" / ")
    if parts[0] == "Train" and len(parts) > 2:
        question, answer = parts[1].replace("Equipment ", ""), " / ".join(parts[2:])
    else:
        question, answer = parts[0].split(" ", 1)[-1], " / ".join(parts[1:])
    question = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", question).capitalize()
    answer = answer.replace(" - ", "–").lower() if answer[:1].isupper() and not answer.isupper() else answer
    return f"{question}: {answer}" if answer else question


# Average the seeds: one row per (setting, model, event), scores averaged over the seeds.
def _mean_over_seeds(r, keys):
    scores = ["precision", "recall", "f1", "ap"]
    return r.groupby(keys, as_index=False, sort=False).agg({**{c: "mean" for c in scores}, "n_test": "first"})

# The newest RQ1 results that have all three models: every seed_*.csv in that folder, averaged.
# run_baselines.py never overwrites, so a new run goes to baselines_2/, baselines_3/, ...
def rq1_results():
    folders = sorted({f.parent for f in RQ1_DIRS.glob("baselines*/seed_*.csv")},
                     key=lambda d: max(f.stat().st_mtime for f in d.glob("seed_*.csv")), reverse=True)
    for d in folders:
        r = pd.concat([pd.read_csv(f) for f in sorted(d.glob("seed_*.csv"))], ignore_index=True)
        if set(MODEL_NAMES) <= set(r["model"]):
            return _mean_over_seeds(r, ["setting", "model", "label"])
    return pd.read_csv(OLD_RQ1_CSV) if OLD_RQ1_CSV.is_file() else None

# Read every model result that exists. Each part is None until its script has been run,
# and the website hides the parts that are missing.
def result_stats():
    rq1 = rq1_results()
    neural = neural_stats()
    out = {"rq1": rq1_stats(rq1) if rq1 is not None else None,
           "rq2": rq2_stats(neural), "rq3": rq3_stats(), "neural": neural}
    return out if any(out.values()) else None

# Only run this part when you run the file directly.
if __name__ == "__main__":
    # Read the CSV and clean up extra spaces in the column names.
    print(f"Reading {RAW}")
    df = pd.read_csv(RAW, low_memory=False)
    df.columns = [" ".join(str(c).split()) for c in df.columns]

    # Put everything together: data counts, split sizes, model results,
    # and the milestones from progress.json.
    progress = json.loads((SITE_DIR / "progress.json").read_text(encoding="utf-8"))
    slides = progress.get("slides")
    if slides:
        slides["available"] = (SITE_DIR / slides.get("file", "")).is_file()
        
    site = {
        "data": data_stats(df),
        "splits": split_stats(),
        "results": result_stats(),
        "progress": progress,
    }

    out = SITE_DIR / "site_data.js"
    out.write_text("// Generated by build_site_data.py. Do not edit by hand.\nwindow.SITE_DATA = "
                   + json.dumps(site, indent=1, ensure_ascii=False) + ";\n", encoding="utf-8")
    
    print(f"Wrote {out}")
    print(f"  {site['data']['reports']:,} reports, {len(site['data']['per_year'])} years, "
          f"results: {', '.join(k.upper() for k, v in (site['results'] or {}).items() if v) or 'none found'}, "
          f"splits: {site['splits'] or 'none found'}")