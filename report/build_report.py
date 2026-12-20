import json, pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak

S = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=S["Heading1"], textColor=colors.HexColor("#064A56"), fontSize=18)
H2 = ParagraphStyle("h2", parent=S["Heading2"], textColor=colors.HexColor("#064A56"), fontSize=13, spaceBefore=10)
B = ParagraphStyle("b", parent=S["BodyText"], fontSize=9.5, leading=13)
C = ParagraphStyle("c", parent=B, fontSize=8, textColor=colors.grey)
summ = json.load(open("outputs/summary.json")); dq = summ["data_quality"]
cv = pd.read_csv("outputs/cv_results.csv"); ab = pd.read_csv("outputs/ablation_quote_signal.csv")

def tbl(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .3, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F5")])]))
    return t

def P(x): return Paragraph(x, B)
doc = SimpleDocTemplate("report/Freight_Rate_Report.pdf", pagesize=letter, leftMargin=.8*inch, rightMargin=.8*inch, topMargin=.7*inch, bottomMargin=.7*inch)
s = [Paragraph("Freight Rate Prediction: Validation Approach and Results", H1)]
s += [P("<b>Task.</b> Predict <font face='Courier'>posted_rate</font> for 12,000 loads dated Nov-Dec 2025 using 48,000 labelled loads dated Jan-Oct 2025."),
Paragraph("1. Data split and validation approach", H2),
P("The labelled data covers 2025-01-01 to 2025-10-31 and the loads to be predicted cover 2025-11-01 to 2025-12-31, so the problem is a <b>forecast into the future</b>, not an interpolation. "
  "A random K-fold split would leak same-period information (loads on the same day share one market level) and would overstate accuracy. I therefore used <b>rolling-origin (forward-chaining) cross-validation</b>: "
  "for k = 7, 8, 9, 10 the model is trained on all months before k and tested on month k. Each fold's cleaning, outlier detection and fitting uses only its training months. "
  "The final model is refit on all 48,000 labelled rows. Market-index features are built from feature columns only (never labels), so using validation-period dates is legitimate."),
Paragraph("Rolling-origin CV results", H2)]
rows = [["Fold", "n", "MAE (clean)", "RMSE (clean)", "MAPE % (clean)", "MdAPE %", "MAE (all rows)"]]
for r in cv.itertuples():
    rows.append([r.fold, r.n, f"${r.clean_MAE:.0f}", f"${r.clean_RMSE:.0f}", f"{r._10:.2f}", f"{r._11:.2f}", f"${r.all_MAE:.0f}"])
m = cv.mean(numeric_only=True)
rows.append(["Mean", "", f"${m.clean_MAE:.0f}", f"${m.clean_RMSE:.0f}", f"{m['clean_MAPE_%']:.2f}", f"{m['clean_MdAPE_%']:.2f}", f"${m.all_MAE:.0f}"])
s += [tbl(rows, [1.9*inch, .5*inch, .8*inch, .85*inch, .9*inch, .65*inch, .9*inch]),
Paragraph("'Clean' excludes test rows whose posted rate is a corrupted value (see section 2); 'all rows' scores every row, so a handful of x2-5 or x0.2-0.4 outliers dominate its RMSE (about $630) and no model can predict them.", C),
Paragraph("2. Key findings and data-quality issues", H2),
P(f"<b>Corrupted target values ({dq['target_outliers_removed']} rows, {dq['target_outlier_pct']:.1f}%).</b> After a robust fit, residuals are tightly clustered (about 3% noise) except for a separate group whose rate is either 0.17-0.46x or 2.3-5.5x the expected value, with nothing in between. "
  "These are treated as data errors: they are flagged with a robust (absolute-loss) model and dropped from training only. Predictions target the typical (median) rate."),
Image("outputs/target_outliers.png", width=5.6*inch, height=2.4*inch),
P(f"<b>Sign and missing values.</b> {dq['negative_weight_train']} train / {dq['negative_weight_val']} validation weights are negative (sign errors, absolute value taken); {dq['missing_weight_train']} / {dq['missing_weight_val']} weights are missing (training median); "
  f"{dq['missing_market_index_train']} / {dq['missing_market_index_val']} market_index values are missing (handled by using the date-level average, which also removes row-level noise). No duplicate loads. Short hauls have a 70-mile floor and a higher rate per mile, which the model captures through log distance."),
P("<b>quote_signal is a trap (distribution drift).</b> In Jan-Mar, Jun and Sep it equals the realised rate per mile to within about 1% (correlation with expected rate 0.97). In Apr, May, Jul and Oct the relationship flips sign (-0.95). "
  "In Aug and in both validation months it is uncorrelated with everything (about 0). A model that learns to trust it looks excellent on most training months and fails on the validation period. It is also absent from the December chart inputs, so I excluded it."),
Image("outputs/quote_signal_drift.png", width=5.4*inch, height=2.4*inch)]
rows = [["Test month", "Features", "MAE", "MAPE %"]]
for r in ab.itertuples(): rows.append([f"Aug (noise regime, like Nov-Dec)" if r.test_month == 8 else "Oct (inverted regime)", r.features, f"${r.MAE:.0f}", f"{r._5:.2f}"])
s += [tbl(rows, [2.3*inch, 1.7*inch, .8*inch, .8*inch]),
Paragraph("Ablation on clean rows. In the noise regime that matches the validation period, adding quote_signal makes the model worse (MAE $64 vs $44).", C),
P("<b>Other drivers.</b> Rate per mile falls with distance (about $2.9/mi under 150 mi to $1.9/mi over 2,500 mi); Reefer and Flatbed cost about 8-13% more per mile than Dry Van; heavier loads cost more. "
  "The residual daily price level is a smooth series (lag-1 autocorrelation 0.96, about +-5%) that tracks market_index (correlation about 0.7). market_index also has a weekly cycle, which carries into the prediction (the sawtooth in the December chart) and agrees with a roughly 2.5% weekday effect in the labelled rates."),
Paragraph("3. Model", H2),
P("Target is log(rate). Features: log distance, equipment, absolute weight (median filled), pickup/delivery coordinates, and a smoothed market index (geometric mean of the date-level average and a slow EWM, alpha 0.01). "
  "The final model is an equal blend of (a) HistGradientBoosting and (b) a cubic-spline plus one-hot (equipment, pickup, delivery) ridge regression. The two are about equally accurate on their own (near the 3% noise floor) and the blend is slightly better and more stable. "
  "Features not used: month (unseen for Nov-Dec, would not extrapolate), quote_signal (drift), day of week/day of month (did not help in CV)."),
PageBreak(),
Paragraph("4. Fixed December prediction chart (from score.py)", H2),
Image("scorer_results/candidate_december.png", width=6.6*inch, height=2.2*inch),
P("Inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Coordinates come from the labelled data; market index for each December date comes from that date's validation-set loads. "
  "<b>Limitation:</b> no labelled data exists for Nov-Dec, so any seasonal or holiday effect not reflected in the market index cannot be learned. The latent price level is only partly explained by the index (r about 0.7), which is the main remaining source of uncertainty for December."),
Paragraph("5. Reproduction", H2),
P("<font face='Courier'>pip install -r requirements.txt; python run_pipeline.py</font> writes validation_predictions.csv, december_chart_predictions.csv, and scorer_results/candidate_december.png, and runs the provided score.py (all 12,000 + 31 rows validated).")]
doc.build(s)
