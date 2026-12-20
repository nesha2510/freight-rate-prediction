"""End-to-end: EDA figures, temporal CV, ablation, final fit, predictions, scorer.
Usage: python run_pipeline.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from freight import (HGB_FEATURES, RateModel, Featurizer, hgb, load, metrics)

DATA, OUT = "data", Path("outputs")
OUT.mkdir(exist_ok=True)
train_raw, val_raw = load(DATA)
fz = Featurizer(train_raw, extra_feature_frames=[val_raw])
T, V = fz.transform(train_raw), fz.transform(val_raw)
T["month"] = T["date"].dt.month
V["month"] = V["date"].dt.month

# ---------- data-quality summary ----------
dq = {
    "train_rows": len(T), "val_rows": len(V),
    "train_date_range": [str(T.date.min().date()), str(T.date.max().date())],
    "val_date_range": [str(V.date.min().date()), str(V.date.max().date())],
    "missing_weight_train": int(train_raw.weight.isna().sum()), "missing_weight_val": int(val_raw.weight.isna().sum()),
    "missing_market_index_train": int(train_raw.market_index.isna().sum()), "missing_market_index_val": int(val_raw.market_index.isna().sum()),
    "negative_weight_train": int((train_raw.weight < 0).sum()), "negative_weight_val": int((val_raw.weight < 0).sum()),
}
rpm = train_raw.posted_rate / train_raw.distance
T["y"] = np.log(T.posted_rate)

# ---------- quote_signal drift diagnostic ----------
T["qs_ratio"] = T.quote_signal / rpm
base = hgb(iters=200).fit(T[HGB_FEATURES], T.y - T.ld)  # base model for rate per mile, no quote_signal
T["base_lrpm"] = base.predict(T[HGB_FEATURES])
V["base_lrpm"] = base.predict(V[HGB_FEATURES])
drift = []
for name, d in (("train", T), ("validation", V)):
    for m, g in d.groupby("month"):
        drift.append({"set": name, "month": int(m), "corr_logqs_logdist": float(np.corrcoef(np.log(g.quote_signal), g.ld)[0, 1]),
                      "corr_logqs_basepred": float(np.corrcoef(np.log(g.quote_signal), g.base_lrpm)[0, 1])})
drift = pd.DataFrame(drift)
drift.to_csv(OUT / "quote_signal_drift.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=170)
lbl = [f"{r.set[0].upper()}{r.month}" for r in drift.itertuples()]
cols = ["#064A56" if r.set == "train" else "#E07B39" for r in drift.itertuples()]
ax.bar(range(len(drift)), drift.corr_logqs_basepred, color=cols)
ax.set_xticks(range(len(drift))); ax.set_xticklabels([f"{r.month}" for r in drift.itertuples()])
ax.axhline(0, color="k", lw=.6); ax.set_ylabel("corr(quote_signal, expected rate/mi)"); ax.set_xlabel("month (teal = train 2025, orange = validation)")
ax.set_title("quote_signal changes meaning over time", loc="left", fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "quote_signal_drift.png"); plt.close(fig)

# ---------- outlier diagnostics ----------
rm_all = RateModel().fit(T, T.posted_rate)
T["outlier"] = rm_all.outliers_.values
oof_ratio = np.exp(T.y - hgb("absolute_error", 200).fit(T[HGB_FEATURES][~T.outlier], T.y[~T.outlier]).predict(T[HGB_FEATURES]))
dq["target_outliers_removed"] = int(T.outlier.sum())
dq["target_outlier_pct"] = float(100 * T.outlier.mean())
fig, ax = plt.subplots(figsize=(8, 3.4), dpi=170)
ax.hist(np.log10(oof_ratio.clip(0.1, 6)), bins=120, color="#064A56")
ax.set_yscale("log"); ax.set_xlabel("log10(actual rate / model rate)"); ax.set_ylabel("loads (log scale)")
ax.set_title("1.4% of posted rates are corrupted (x0.2-0.45 or x2.3-5.5)", loc="left", fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "target_outliers.png"); plt.close(fig)

# ---------- temporal rolling-origin CV ----------
# Validation set is the *future* (Nov-Dec), so every fold trains on earlier months only.
rows = []
for m in (7, 8, 9, 10):
    tr, te = T[T.month < m], T[T.month == m]
    model = RateModel().fit(tr, tr.posted_rate)
    p = model.predict(te)
    inl = np.abs(np.log(te.posted_rate) - np.log(p)) < 0.5
    rows.append({"fold": f"train Jan-{m-1} -> test month {m}", "n": len(te),
                 **{f"all_{k}": v for k, v in metrics(te.posted_rate, p).items()},
                 **{f"clean_{k}": v for k, v in metrics(te.posted_rate[inl], p[inl]).items()}})
cv = pd.DataFrame(rows)
cv.to_csv(OUT / "cv_results.csv", index=False)
print(cv.round(2).to_string())

# ---------- ablation: why quote_signal is excluded ----------
abl = []
for m in (8, 10):  # Aug = noise regime (like Nov/Dec); Oct = inverted regime
    tr, te = T[T.month < m], T[T.month == m]
    for name, feats in (("without quote_signal", HGB_FEATURES), ("with quote_signal", HGB_FEATURES + ["quote_signal"])):
        keep = ~RateModel().fit(tr, tr.posted_rate).outliers_.values
        g = hgb().fit(tr[feats][keep], tr.y[keep])
        p = np.exp(g.predict(te[feats]))
        inl = np.abs(np.log(te.posted_rate) - np.log(p)) < 0.5
        abl.append({"test_month": m, "features": name, **metrics(te.posted_rate[inl], p[inl])})
abl = pd.DataFrame(abl)
abl.to_csv(OUT / "ablation_quote_signal.csv", index=False)
print(abl.round(2).to_string())

# ---------- final model + predictions ----------
final = rm_all
V["predicted_rate"] = final.predict(V)
tmpl = pd.read_csv(f"{DATA}/validation_predictions_template.csv")
sub = tmpl[["load_id"]].merge(pd.DataFrame({"load_id": val_raw.load_id, "predicted_rate": V.predicted_rate.round(2).values}), on="load_id", how="left")
assert sub.predicted_rate.notna().all() and len(sub) == 12000
sub.to_csv("validation_predictions.csv", index=False)

# December chart: features for fixed inputs, market index taken from validation features of each date
dec = pd.read_csv(f"{DATA}/december_chart_inputs.csv")
coords = pd.concat([train_raw, val_raw]).groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
dcoords = pd.concat([train_raw, val_raw]).groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
D = dec.copy()
D["date"] = pd.to_datetime(D["date"])
D[["pickup_lat", "pickup_lon"]] = coords.loc["Lexington"].values
D[["delivery_lat", "delivery_lon"]] = dcoords.loc["Fort Wayne"].values
D["market_index"] = D["date"].map(fz.mi_by_date)
D = fz.transform(D)
dec["predicted_rate"] = final.predict(D).round(2)
dec.to_csv("december_chart_predictions.csv", index=False)

json.dump({"data_quality": dq, "cv_mean_all": cv.filter(like="all_").mean().to_dict(), "cv_mean_clean": cv.filter(like="clean_").mean().to_dict()},
          open(OUT / "summary.json", "w"), indent=2, default=float)

subprocess.run([sys.executable, "score.py", "--predictions", "validation_predictions.csv",
                "--december-predictions", "december_chart_predictions.csv", "--output-dir", "scorer_results"], check=True)
print(dec[["date", "predicted_rate"]].iloc[::5].to_string())
