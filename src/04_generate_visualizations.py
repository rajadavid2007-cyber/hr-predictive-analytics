"""
04_generate_visualizations.py
Week 4: HR Metrics & Predictive Analytics — Stage 4: Publication-Grade Visualizations
Author: Rajapandi D

Generates 10 colorblind-safe (Okabe-Ito-aligned) 200-DPI evaluation charts directly
from verified Stage 1-3 CSV, JSON, and serialized joblib outputs:
  fig01_data_prep_and_features.png
  fig02_cv_model_comparison.png
  fig03_roc_and_pr_curves.png
  fig04_threshold_and_confusion_matrices.png
  fig05_calibration_and_gains.png
  fig06_feature_importance_and_ors.png
  fig07_decision_tree_and_pdp.png
  fig08_performance_leakage_audit.png
  fig09_fairness_audit.png
  fig10_error_analysis_and_roi.png
"""
import json
import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import confusion_matrix
from sklearn.tree import plot_tree

os.makedirs("figures", exist_ok=True)

# Colorblind-safe Okabe-Ito-aligned palette
NAVY    = "#1B365D"
TEAL    = "#2A9D8F"
CORAL   = "#D95F02"
AMBER   = "#E69F00"
SLATE   = "#64748B"
INDIGO  = "#456990"
PURPLE  = "#7C3AED"
BORDER  = "#CBD5E1"
L_TEAL  = "#E6F4F1"
L_CORAL = "#FFF2EA"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER, "axes.linewidth": 0.85,
    "axes.titlesize": 9.8, "axes.titleweight": "bold",
    "axes.labelsize": 8.2, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    "legend.fontsize": 6.9, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.45,
    "text.parse_math": False,
})

def add_footer(fig, txt, y=0.008):
    fig.text(0.5, y, txt, ha="center", va="bottom", fontsize=6.9, color=SLATE, style="italic")

# Load verified Stage 1-3 outputs
df        = pd.read_csv("data/hr_modeling_clean.csv")
te_idx    = pd.read_csv("data/test_idx.csv")["idx"].values
df_te     = df.iloc[te_idx].copy().reset_index(drop=True)
prep_m    = json.load(open("data/prep_meta.json", encoding="utf-8"))
eval_b    = json.load(open("data/eval_bundle.json", encoding="utf-8"))
card      = json.load(open("models/model_card.json", encoding="utf-8"))

df_eng    = pd.read_csv("tables/feature_engineering_summary.csv")
df_cv     = pd.read_csv("tables/cv_model_comparison.csv")
df_test   = pd.read_csv("tables/test_model_comparison.csv")
df_thr_sw = pd.read_csv("tables/threshold_sweep_oof.csv")
df_thr_cm = pd.read_csv("tables/threshold_comparison_test.csv")
df_gains  = pd.read_csv("tables/test_gains_deciles.csv")
df_imp    = pd.read_csv("tables/permutation_importance.csv")
df_ors    = pd.read_csv("tables/logistic_adjusted_ors.csv")
df_leak   = pd.read_csv("tables/perf_leakage_audit.csv")
df_fair   = pd.read_csv("tables/fairness_audit.csv")
df_ea     = pd.read_csv("tables/error_analysis_summary.csv")
df_roi    = pd.read_csv("tables/business_roi_matrix.csv")
df_preds  = pd.read_csv("data/test_predictions.csv")

# ==============================================================================
# FIG 01: Data Preparation, Target Imbalance & Log Income Transformation
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [0.9, 1.15, 1.2], "wspace": 0.30})
fig.patch.set_facecolor("white")

# A. Stratified Target Balance (Train vs Test)
labels_a = ["Train Set\n(n = 1,176)", "Test Set\n(n = 294)"]
stay_pct = [(prep_m["n_train"] - prep_m["n_train_left"]) / prep_m["n_train"] * 100,
            (prep_m["n_test"] - prep_m["n_test_left"]) / prep_m["n_test"] * 100]
leave_pct = [prep_m["n_train_left"] / prep_m["n_train"] * 100,
             prep_m["n_test_left"] / prep_m["n_test"] * 100]
xa = np.arange(2)
axes[0].bar(xa, stay_pct, width=0.52, color=TEAL, label="Stayed (~83.9%)")
axes[0].bar(xa, leave_pct, bottom=stay_pct, width=0.52, color=CORAL, label="Left / Attrition (~16.1%)")
for i in range(2):
    axes[0].text(i, stay_pct[i] / 2, f"{stay_pct[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    axes[0].text(i, stay_pct[i] + leave_pct[i] / 2, f"{leave_pct[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
axes[0].set_xticks(xa); axes[0].set_xticklabels(labels_a, fontweight="bold")
axes[0].set_ylim(0, 114); axes[0].set_ylabel("Share of Employees (%)")
axes[0].set_title("A. Stratified 80/20 Split Balance", color=NAVY, loc="left", pad=8)
axes[0].legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4); axes[0].grid(True, axis="y")

# B. Raw vs Log MonthlyIncome Skewness
inc_raw = df["MonthlyIncome"].values / 1000.0
axes[1].hist(inc_raw, bins=26, color=NAVY, alpha=0.82, edgecolor="white")
axes[1].axvline(df["MonthlyIncome"].mean()/1000.0, color=CORAL, ls="--", lw=1.6, label=f"Mean: {prep_m['income_mean']:,.0f}")
axes[1].axvline(df["MonthlyIncome"].median()/1000.0, color=AMBER, ls="-", lw=1.8, label=f"Median: {prep_m['income_median']:,.0f}")
axes[1].set_xlabel("Monthly Income (k Source Units)"); axes[1].set_ylabel("Employee Count")
axes[1].set_title(f"B. Raw Pay Skew ({prep_m['income_skew_raw']:.2f} → Log: {prep_m['income_skew_log']:.2f})", color=NAVY, loc="left", pad=8)
axes[1].legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); axes[1].grid(True, axis="y")

# C. Engineered Feature Separation (Leave vs Stay % difference relative to Stay mean)
fe_plot = df_eng[df_eng["feature"].isin(["OT_x_FreqTravel", "NoStock_Junior", "LongCommute_flag", "RoleIsSalesRep", "PromoStagnation", "SatisfactionIndex", "TenureRatio", "ManagerStability"])].copy()
fe_plot["rel_diff_pct"] = (fe_plot["mean_leave"] - fe_plot["mean_stay"]) / np.maximum(np.abs(fe_plot["mean_stay"]), 1e-4) * 100.0
fe_plot = fe_plot.sort_values("rel_diff_pct", ascending=True).reset_index(drop=True)
yc = np.arange(len(fe_plot))
cols_c = [CORAL if v > 0 else TEAL for v in fe_plot["rel_diff_pct"]]
axes[2].axvline(0, color=NAVY, lw=1.1)
axes[2].barh(yc, fe_plot["rel_diff_pct"], color=cols_c, height=0.60, edgecolor="white")
for i, v in enumerate(fe_plot["rel_diff_pct"]):
    axes[2].text(v + (3.5 if v > 0 else -3.5), i, f"{v:+.0f}%", va="center", ha="left" if v > 0 else "right", fontsize=6.5, fontweight="bold", color=cols_c[i])
axes[2].set_yticks(yc); axes[2].set_yticklabels(fe_plot["feature"], fontsize=6.9, fontweight="bold")
axes[2].set_xlim(-62, 328); axes[2].set_xlabel("Leave vs. Stay Mean (% Difference)")
axes[2].set_title("C. Domain Feature Signal (Leave vs. Stay)", color=NAVY, loc="left", pad=8); axes[2].grid(True, axis="x")

fig.suptitle("Stage 1 Data Preparation: Stratified Imbalance Handling & Engineered HR Features", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, f"n = 1,470 calibrated IBM HR twin (237 leavers = 16.12%). 7 constant/ID/noise-rate columns dropped; 10+ domain features engineered safely.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: data/hr_modeling_clean.csv & tables/feature_engineering_summary.csv (Gender excluded from ML inputs). Author: Rajapandi D.")
plt.subplots_adjust(left=0.05, right=0.97, top=0.81, bottom=0.14)
fig.savefig("figures/fig01_data_prep_and_features.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 02: 5-Fold CV ROC-AUC Stability & CV vs. Holdout Test Leaderboard
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})
fig.patch.set_facecolor("white")

m_ord = df_cv["model"].tolist()[::-1]
fold_lists = [card["cv_folds_roc_auc"][m] for m in m_ord]
ym = np.arange(len(m_ord))
bp = ax1.boxplot(fold_lists, positions=ym, vert=False, patch_artist=True, widths=0.55, showfliers=False,
                 medianprops=dict(color="white", lw=1.8), whiskerprops=dict(color=SLATE), capprops=dict(color=SLATE))
for patch, m in zip(bp["boxes"], m_ord):
    patch.set_facecolor(TEAL if m == card["champion_raw"] else (SLATE if "Dummy" in m else INDIGO))
    patch.set_alpha(0.85); patch.set_edgecolor("white")
for i, fl in enumerate(fold_lists):
    ax1.scatter(fl, np.full(len(fl), i), color="#0F172A", s=20, zorder=4, alpha=0.75)
ax1.axvline(0.5, color=CORAL, ls="--", lw=1.0, label="Random Chance (0.50)")
ax1.set_yticks(ym); ax1.set_yticklabels([m.replace("HistGradientBoosting", "HistGBR") for m in m_ord], fontsize=7.6, fontweight="bold")
ax1.set_xlim(0.44, 0.94); ax1.set_xlabel("5-Fold Stratified CV ROC-AUC (Dots = Individual Folds)")
ax1.set_title("A. Training Cross-Validation Stability (n = 1,176)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.7); ax1.grid(True, axis="x")

# B. CV vs Test ROC-AUC + Test PR-AUC
cmp = df_cv[["model", "cv_roc_auc_mean"]].merge(df_test[["model", "test_roc_auc", "test_pr_auc"]], on="model").sort_values("test_roc_auc", ascending=True).reset_index(drop=True)
yc2 = np.arange(len(cmp)); h = 0.27
ax2.barh(yc2 + h, cmp["cv_roc_auc_mean"], height=h, color=INDIGO, label="Train 5-Fold CV ROC-AUC")
ax2.barh(yc2, cmp["test_roc_auc"], height=h, color=TEAL, label="Holdout Test ROC-AUC")
ax2.barh(yc2 - h, cmp["test_pr_auc"], height=h, color=CORAL, label="Holdout Test PR-AUC")
for i, r in cmp.iterrows():
    ax2.text(r["test_roc_auc"] + 0.008, i, f"{r['test_roc_auc']:.3f}", va="center", fontsize=6.2, fontweight="bold", color=TEAL)
ax2.set_yticks(yc2); ax2.set_yticklabels([m.replace("HistGradientBoosting", "HistGBR") for m in cmp["model"]], fontsize=7.6, fontweight="bold")
ax2.set_xlim(0.0, 1.00); ax2.set_xlabel("Metric Score (0–1)")
ax2.set_title("B. Generalization Check: CV vs. Untouched Test (n = 294)", color=NAVY, loc="left", pad=8)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4); ax2.grid(True, axis="x")

fig.suptitle("Model Selection: L2 Logistic Regression Leads Both Cross-Validation & Holdout Test", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Champion selected strictly by Train CV ROC-AUC (0.8368 ± 0.0394) without test peeking; Test ROC-AUC reaches 0.8507 (PR-AUC 0.5308).", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/cv_model_comparison.csv, tables/test_model_comparison.csv & models/model_card.json. Author: Rajapandi D.")
plt.subplots_adjust(left=0.11, right=0.97, top=0.81, bottom=0.14)
fig.savefig("figures/fig02_cv_model_comparison.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 03: Holdout Test ROC Curves & Precision-Recall Curves
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"wspace": 0.24})
fig.patch.set_facecolor("white")

palette_m = {
    "LogisticRegression":   (TEAL, "-", 2.5),
    "SVM_RBF":              (NAVY, "--", 1.8),
    "RandomForest":         (AMBER, "-.", 1.7),
    "HistGradientBoosting": (CORAL, "-", 1.6),
    "ExtraTrees":           (INDIGO, ":", 1.6),
    "DecisionTree":         (PURPLE, "-.", 1.4),
    "Dummy_Stratified":     (SLATE, ":", 1.2),
}
test_lookup = df_test.set_index("model")
for mn in df_test["model"].tolist():
    col, ls, lw = palette_m[mn]
    lbl_s = mn.replace("HistGradientBoosting", "HistGBR").replace("Dummy_Stratified", "Dummy")
    rc = eval_b["roc_curves"][mn]
    pc = eval_b["pr_curves"][mn]
    ax1.plot(rc["fpr"], rc["tpr"], color=col, ls=ls, lw=lw, label=f"{lbl_s} (AUC={test_lookup.loc[mn,'test_roc_auc']:.3f})")
    ax2.plot(pc["rec"], pc["prec"], color=col, ls=ls, lw=lw, label=f"{lbl_s} (AP={test_lookup.loc[mn,'test_pr_auc']:.3f})")

ax1.plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=0.9)
ax1.set_xlabel("False Positive Rate (1 − Specificity)"); ax1.set_ylabel("True Positive Rate (Recall)")
ax1.set_title("A. Holdout Test ROC Curves (n = 294, 47 Leavers)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5); ax1.grid(True)

base_p = eval_b["test_attrition_rate"]
ax2.axhline(base_p, color="#94A3B8", ls="--", lw=1.0, label=f"No-Skill Prevalence ({base_p*100:.1f}%)")
ax2.set_xlabel("Recall (Share of Leavers Caught)"); ax2.set_ylabel("Precision (Share of Flags Correct)")
ax2.set_xlim(0, 1.02); ax2.set_ylim(0, 1.05)
ax2.set_title("B. Precision–Recall Curves (Imbalanced Target Focus)", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.3); ax2.grid(True)

fig.suptitle("Discrimination Performance: Logistic Regression Dominates ROC & PR Space", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "On a 16.0% test prevalence, PR-AUC clearly distinguishes true early-warning skill: LogisticRegression AP = 0.531 (3.3× prevalence baseline).", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: data/eval_bundle.json & tables/test_model_comparison.csv (untouched 20% stratified holdout). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.14)
fig.savefig("figures/fig03_roc_and_pr_curves.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 04: OOF Threshold Optimization & Confusion Matrices (t=0.50 vs t=0.11)
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.32, 0.92, 0.92], "wspace": 0.46})
fig.patch.set_facecolor("white")

ax1.plot(df_thr_sw["threshold"], df_thr_sw["recall"], color=TEAL, lw=2.2, label="Recall (Leavers Caught)")
ax1.plot(df_thr_sw["threshold"], df_thr_sw["precision"], color=NAVY, lw=2.0, label="Precision")
ax1.plot(df_thr_sw["threshold"], df_thr_sw["f1"], color=AMBER, lw=2.0, ls="--", label="F1 Score")
ax1_r = ax1.twinx(); ax1_r.spines["top"].set_visible(False)
ax1_r.plot(df_thr_sw["threshold"], df_thr_sw["expected_cost_k"], color=CORAL, lw=2.0, ls="-.", label="OOF Cost ($k, Right)")
ax1_r.set_ylabel("Expected Error Cost ($k)", color=CORAL, fontsize=7.8, fontweight="bold")
tc = eval_b["thresholds"]["hr_cost"]; tf = eval_b["thresholds"]["f1"]
ax1.axvline(tc, color=CORAL, ls=":", lw=1.4); ax1.text(tc + 0.015, 0.94, f"Cost-Opt\nt={tc:.2f}", fontsize=6.2, fontweight="bold", color=CORAL, va="top")
ax1.axvline(tf, color=AMBER, ls=":", lw=1.2); ax1.text(tf + 0.015, 0.94, f"F1-Opt\nt={tf:.2f}", fontsize=6.1, fontweight="bold", color="#B45309", va="top")
ax1.axvline(0.50, color=SLATE, ls=":", lw=1.2); ax1.text(0.515, 0.94, "Default\nt=0.50", fontsize=6.1, fontweight="bold", color=SLATE, va="top")
ax1.set_xlabel("Decision Threshold (t)"); ax1.set_ylabel("Score (0–1)")
ax1.set_ylim(0, 1.05); ax1.set_xlim(0.05, 0.72)
ax1.set_title("A. Train OOF Threshold Sweep ($28k FN / $2.5k FP)", color=NAVY, loc="left", pad=8)
l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax1_r.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.1)
ax1.grid(True)

def draw_cm(ax, row, ttl):
    mat = np.array([[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]])
    colors_cm = [[L_TEAL, "#FFFBEB"], [L_CORAL, TEAL]]
    for r in range(2):
        for c in range(2):
            rect = mpatches.Rectangle((c, 1 - r), 1, 1, facecolor=colors_cm[r][c], edgecolor="white", lw=2.2)
            ax.add_patch(rect)
            tc_txt = "white" if (r == 1 and c == 1) else NAVY
            tag = ["TN\n(Stay OK)", "FP\n(Check-In)", "FN\n(Missed!)", "TP\n(Caught!)"][r * 2 + c]
            ax.text(c + 0.5, 1.5 - r + 0.10, f"{mat[r, c]}", ha="center", va="center", fontsize=16, fontweight="bold", color=tc_txt)
            ax.text(c + 0.5, 1.5 - r - 0.19, tag, ha="center", va="center", fontsize=7.0, fontweight="bold", color=tc_txt)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Pred: Stay", "Pred: Flag"], fontsize=7.4, fontweight="bold")
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["Actual:\nLeave", "Actual:\nStay"], fontsize=7.4, fontweight="bold")
    ax.set_title(f"{ttl}\nRec={row['recall']*100:.1f}% | Cost=${row['test_cost_k']:,.1f}k", color=NAVY, loc="left", pad=8, fontsize=8.7)
    for sp in ax.spines.values(): sp.set_visible(False)

draw_cm(ax2, df_thr_cm.iloc[0], "B. Test CM: Default t = 0.50")
draw_cm(ax3, df_thr_cm.iloc[3], f"C. Test CM: Cost-Opt t = {tc:.2f}")

fig.suptitle("Cost-Sensitive Threshold Tuning Cuts Missed Leavers From 35 Down to 4", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Lowering cutoff t from 0.50 → 0.11 (selected solely on Train OOF) lifts test recall 25.5% → 91.5% and cuts expected cost $1,000.0k → $332.0k.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/threshold_sweep_oof.csv & tables/threshold_comparison_test.csv (Test n = 294, 47 leavers). Author: Rajapandi D.")
plt.subplots_adjust(left=0.05, right=0.97, top=0.80, bottom=0.22)
fig.savefig("figures/fig04_threshold_and_confusion_matrices.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 05: Calibration Reliability Curve & Test Cumulative Gains / Lift
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"wspace": 0.25})
fig.patch.set_facecolor("white")

ax1.plot([0, 0.65], [0, 0.65], color=SLATE, ls="--", lw=1.2, label="Perfect Calibration")
ax1.plot(eval_b["calib_raw"]["pred"], eval_b["calib_raw"]["true"], color=TEAL, marker="o", ms=7.2, lw=2.3,
         label=f"LogisticRegression (Brier = {df_test[df_test['model']=='LogisticRegression']['brier'].iloc[0]:.4f})")
ax1.fill_between([0, 0.65], [0, 0.65], color="#E2E8F0", alpha=0.18)
ax1.set_xlim(0, 0.62); ax1.set_ylim(0, 0.62)
ax1.set_xlabel("Mean Predicted Probability"); ax1.set_ylabel("Observed Attrition Fraction")
ax1.set_title("A. Probability Calibration (8 Quantile Bins, Test)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.9); ax1.grid(True)

# B. Cumulative Gains Curve + Top-Decile Highlight
xs_g = np.concatenate([[0.0], df_gains["cum_staff_pct"].values])
ys_g = np.concatenate([[0.0], df_gains["cum_leavers_pct"].values])
ax2.plot([0, 100], [0, 100], color=SLATE, ls="--", lw=1.2, label="Random Outreach")
ax2.plot(xs_g, ys_g, color=NAVY, lw=2.4, marker="s", ms=6.2, label="LogisticRegression Gains")
ax2.fill_between(xs_g, ys_g, xs_g, color=L_TEAL, alpha=0.75, label="Lift Over Random")
d10_x, d10_y = float(df_gains.iloc[0]["cum_staff_pct"]), float(df_gains.iloc[0]["cum_leavers_pct"])
d20_x, d20_y = float(df_gains.iloc[1]["cum_staff_pct"]), float(df_gains.iloc[1]["cum_leavers_pct"])
d50_x, d50_y = float(df_gains.iloc[4]["cum_staff_pct"]), float(df_gains.iloc[4]["cum_leavers_pct"])
for px, py, txt, ox, oy, col in [
    (d10_x, d10_y, f"Top 10%: {d10_y:.1f}%\n(3.24× Lift)", 21, 13, CORAL),
    (d20_x, d20_y, f"Top 20%: {d20_y:.1f}%\n(29 of 47 leavers!)", 33, 45, TEAL),
    (d50_x, d50_y, f"Top 50%: {d50_y:.1f}%", 56, 75, NAVY),
]:
    ax2.scatter([px], [py], color=col, s=85, edgecolor="white", lw=1.2, zorder=5)
    ax2.annotate(txt, xy=(px, py), xytext=(ox, oy), fontsize=6.6, fontweight="bold", color=col,
                 arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=BORDER, alpha=0.92))
ax2.set_xlim(0, 102); ax2.set_ylim(0, 105)
ax2.set_xlabel("% of Workforce Contacted (Ranked by Risk)"); ax2.set_ylabel("% of Actual Leavers Reached")
ax2.set_title("B. Cumulative Gains Curve (Holdout Test, n = 294)", color=NAVY, loc="left", pad=8)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); ax2.grid(True)

fig.suptitle("Calibration & Operational Targeting: Well-Calibrated Scores Power High-Lift Outreach", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Contacting just the top 20% of employees reaches 61.7% of all test leavers (29/47); top 50% reaches 93.6% (44/47).", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: data/eval_bundle.json & tables/test_gains_deciles.csv (uncalibrated L2 LR beat Platt sigmoid: Brier 0.1047 vs 0.1048 OOF). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.14)
fig.savefig("figures/fig05_calibration_and_gains.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 06: Permutation Feature Importance & Adjusted Logistic Odds Ratios
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.38})
fig.patch.set_facecolor("white")

top_i = df_imp.head(12).iloc[::-1].reset_index(drop=True)
yi = np.arange(len(top_i))
ax1.barh(yi, top_i["mean_auc_drop"], xerr=top_i["sd_auc_drop"], height=0.62, color=NAVY, edgecolor="white",
         error_kw=dict(ecolor=CORAL, elinewidth=1.1, capsize=2.5))
for i, r in top_i.iterrows():
    ax1.text(r["mean_auc_drop"] + r["sd_auc_drop"] + 0.001, i, f"{r['mean_auc_drop']:.3f}", va="center", fontsize=6.5, fontweight="bold", color=NAVY)
ax1.set_yticks(yi); ax1.set_yticklabels(top_i["feature"], fontsize=7.2, fontweight="bold")
ax1.set_xlim(0, 0.056); ax1.set_xlabel("Mean Test ROC-AUC Drop When Shuffled (±1 SD, 15 Reps)")
ax1.set_title("A. Top 12 Permutation Importances (Test)", color=NAVY, loc="left", pad=8); ax1.grid(True, axis="x")

od = df_ors.sort_values("adj_or", ascending=True).reset_index(drop=True)
yo = np.arange(len(od))
ax2.axvline(1.0, color=SLATE, ls="--", lw=1.25)
for i, r in od.iterrows():
    sig = r["p_value"] < 0.05
    col = (CORAL if r["adj_or"] > 1 else TEAL) if sig else "#94A3B8"
    ax2.hlines(i, r["ci_lo"], r["ci_hi"], color=col, lw=1.9, alpha=0.85)
    ax2.scatter(r["adj_or"], i, color=col, s=52, edgecolor="white", lw=0.7, zorder=4)
    if r["adj_or"] >= 1.0:
        ax2.text(r["ci_hi"] * 1.07, i, f"{r['adj_or']:.2f}×", va="center", ha="left", fontsize=6.2, fontweight="bold", color=col)
    else:
        ax2.text(r["ci_lo"] * 0.93, i, f"{r['adj_or']:.2f}×", va="center", ha="right", fontsize=6.2, fontweight="bold", color=col)
ax2.set_xscale("log"); ax2.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10]); ax2.set_xticklabels(["0.1×", "0.25×", "0.5×", "1×", "2×", "5×", "10×"], fontsize=7.0)
ax2.set_xlim(0.045, 14.5); ax2.set_yticks(yo); ax2.set_yticklabels(od["factor"], fontsize=6.7, fontweight="bold")
ax2.set_xlabel("Adjusted Odds Ratio (Log Scale, 95% CI, Train Set)")
ax2.set_title("B. Interpretable Logistic Adjusted Odds Ratios", color=NAVY, loc="left", pad=8)
lh = [
    plt.Line2D([0], [0], color=CORAL, marker="o", lw=1.7, markersize=5.5, label="Risk (p < 0.05)"),
    plt.Line2D([0], [0], color=TEAL, marker="o", lw=1.7, markersize=5.5, label="Protective (p < 0.05)"),
    plt.Line2D([0], [0], color="#94A3B8", marker="o", lw=1.7, markersize=5.5, label="NS (p ≥ 0.05)"),
]
ax2.legend(handles=lh, loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4); ax2.grid(True, axis="x")

fig.suptitle("Model Interpretability: Commute, Overtime & Engagement Drive Predicted Risk", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Two complementary lenses agree: OverTime (OR 5.32×), Frequent Travel (3.03×), Commute, & low SatisfactionIndex dominate exit odds.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/permutation_importance.csv (Test) & tables/logistic_adjusted_ors.csv (Train logit fit). Author: Rajapandi D.")
plt.subplots_adjust(left=0.12, right=0.97, top=0.81, bottom=0.13)
fig.savefig("figures/fig06_feature_importance_and_ors.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 07: Interpretable Decision Tree (max_depth=3) & 1D Partial Dependence
# ==============================================================================
fig = plt.figure(figsize=(14.4, 5.7))
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(2, 4, width_ratios=[2.85, 0.78, 0.78, 0.78], height_ratios=[1, 1], hspace=0.50, wspace=0.34, left=0.015, right=0.975, top=0.80, bottom=0.12)

ax_t = fig.add_subplot(gs[:, 0])
dt_pipe = joblib.load("models/hr_interpretable_tree_d3.joblib")
cat_names = list(dt_pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(card["features_cat"]))
short_map = {"MonthlyIncome": "Income", "SatisfactionIndex": "SatIdx", "DistanceFromHome": "Commute", "PromoStagnation": "PromoStag", "OverTime_Yes": "OT_Yes"}
fnames_all = [short_map.get(fn, fn) for fn in (card["features_num"] + cat_names)]
plot_tree(dt_pipe.named_steps["clf"], feature_names=fnames_all, class_names=["Stay", "Leave"],
          filled=True, rounded=True, impurity=False, proportion=True, fontsize=5, ax=ax_t, precision=1)
ax_t.set_title("A. Shallow HR Decision Tree (max_depth = 3, Balanced Weights)", color=NAVY, fontsize=9.4, fontweight="bold", pad=6)

pdp_specs = [
    (gs[0, 1], "OverTime", "OverTime Flag", CORAL, True),
    (gs[0, 2], "JobSatisfaction", "Job Satisfaction (1–4)", TEAL, False),
    (gs[0, 3], "JobLevel", "Job Level (1–5)", NAVY, False),
    (gs[1, 1], "DistanceFromHome", "Commute (km)", CORAL, False),
    (gs[1, 2], "Age", "Age (Years)", INDIGO, False),
]
for loc, fk, xl, col, is_bar in pdp_specs:
    axp = fig.add_subplot(loc)
    g_vals = eval_b["pdp"][fk]["grid"]
    p_vals = eval_b["pdp"][fk]["mean_prob_pct"]
    if is_bar:
        xb = np.arange(len(g_vals))
        axp.bar(xb, p_vals, color=[TEAL, CORAL], width=0.52)
        for i, v in enumerate(p_vals): axp.text(i, v + 0.9, f"{v:.1f}%", ha="center", fontsize=6.7, fontweight="bold", color=NAVY)
        axp.set_xticks(xb); axp.set_xticklabels(g_vals, fontweight="bold", fontsize=7.2)
    else:
        xv = [float(g) for g in g_vals]
        axp.plot(xv, p_vals, color=col, lw=2.2, marker="o", ms=4.2)
        axp.fill_between(xv, 0, p_vals, color=col, alpha=0.12)
    axp.set_ylim(0, 35); axp.set_xlabel(xl, fontsize=7.1); axp.set_ylabel("Mean P(Leave) %" if loc in (gs[0,1], gs[1,1]) else "", fontsize=7.0)
    axp.set_title(f"PDP: {fk}", color=NAVY, fontsize=8.0, loc="left", pad=4); axp.grid(True, axis="y")

ax_n = fig.add_subplot(gs[1, 3]); ax_n.axis("off")
ax_n.add_patch(mpatches.FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.04", facecolor=L_TEAL, edgecolor=TEAL, lw=1.3, transform=ax_n.transAxes))
ax_n.text(0.08, 0.84, "HR RULE SUMMARY", fontsize=7.4, fontweight="bold", color=TEAL, transform=ax_n.transAxes)
ax_n.text(0.08, 0.72, "Highest-risk simple rules:\n• Pay ≤ 3,959 & SatIdx ≤ 2.88\n• Pay ≤ 3,959 & Commute > 11.5\n• Pay > 3,959, OT=Yes & Age ≤ 38\n• Pay > 3,959, OT=No & Stag > 0.63",
          fontsize=5.65, color="#1E293B", va="top", linespacing=1.22, transform=ax_n.transAxes)

fig.suptitle("Plain-English Interpretability: Shallow Decision Tree & Partial Dependence Curves", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Managers can audit 4 clear if-then paths (left) while PDPs show marginal risk holding all other HR features fixed (right).", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: models/hr_interpretable_tree_d3.joblib & data/eval_bundle.json (Test set PDPs). Author: Rajapandi D.")
fig.savefig("figures/fig07_decision_tree_and_pdp.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 08: Secondary Diagnostic — PerformanceRating Target Leakage Audit
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")

# A. Leaky vs Honest PerformanceRating Prediction
lbls_l = ["LR\n(WITH Hike\nLEAKY!)", "RF\n(WITH Hike\nLEAKY!)", "LR\n(WITHOUT\nHonest)", "RF\n(WITHOUT\nHonest)"]
xl = np.arange(4); wl = 0.27
ax1.bar(xl - wl, df_leak["cv_roc_auc"], width=wl*0.92, color=CORAL, label="Train 5-Fold CV ROC-AUC")
ax1.bar(xl, df_leak["test_roc_auc"], width=wl*0.92, color=NAVY, label="Holdout Test ROC-AUC")
ax1.bar(xl + wl, df_leak["test_pr_auc"], width=wl*0.92, color=TEAL, label="Holdout Test PR-AUC")
for i in range(4):
    ax1.text(i, df_leak["test_roc_auc"].iloc[i] + 0.02, f"{df_leak['test_roc_auc'].iloc[i]:.3f}", ha="center", fontsize=6.8, fontweight="bold", color=NAVY)
ax1.axhline(0.50, color=SLATE, ls="--", lw=1.1, label="Random ROC Baseline (0.50)")
ax1.axvline(1.5, color=SLATE, ls=":", lw=1.3)
ax1.set_xticks(xl); ax1.set_xticklabels(lbls_l, fontsize=7.2, fontweight="bold")
ax1.set_ylim(0, 1.15); ax1.set_ylabel("Metric Score (0–1)")
ax1.set_title("A. Predicting PerformanceRating (4 vs. 3): Leakage Trap", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.2); ax1.grid(True, axis="y")

# B. Empirical zero-overlap hike range confirming why leakage occurs
r3 = df[df["PerformanceRating"] == 3]["PercentSalaryHike"]
r4 = df[df["PerformanceRating"] == 4]["PercentSalaryHike"]
ax2.hist(r3, bins=np.arange(10.5, 26.5, 1.0), color=NAVY, alpha=0.82, edgecolor="white", label=f"Rating 3 (n={len(r3)}): 11%–19%")
ax2.hist(r4, bins=np.arange(10.5, 26.5, 1.0), color=CORAL, alpha=0.85, edgecolor="white", label=f"Rating 4 (n={len(r4)}): 20%–25%")
ax2.axvspan(19.0, 20.0, color=AMBER, alpha=0.35, label="Zero-Overlap Gap (19–20%)")
ax2.set_xlabel("PercentSalaryHike (%)"); ax2.set_ylabel("Employee Count")
ax2.set_xticks(range(11, 26)); ax2.set_ylim(0, 182)
ax2.set_title("B. Why Leakage Happens: Deterministic Post-Hoc Hike", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); ax2.grid(True, axis="y")

fig.suptitle("Target-Leakage Audit: Removing Salary Hike Collapses Fake 1.00 AUC to ~0.51–0.61", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "PercentSalaryHike is awarded AFTER PerformanceRating. Using it creates trivial 0.9998–1.0000 AUC; without it, ratings are nearly unpredictable.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/perf_leakage_audit.csv & data/hr_modeling_clean.csv (zero employees rated 1 or 2). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.14)
fig.savefig("figures/fig08_performance_leakage_audit.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 09: Algorithmic Fairness & Disparate-Impact Audit (4/5ths Rule)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.27})
fig.patch.set_facecolor("white")

fl_labels = [f"{r['attribute']}: {r['group']}" for _, r in df_fair.iterrows()][::-1]
fl_dir = df_fair["disparate_impact"].values[::-1]
yf = np.arange(len(fl_labels))
ax1.axvspan(0.80, 1.25, color=L_TEAL, alpha=0.8, label="4/5ths Parity Band (0.80–1.25)")
ax1.axvline(1.0, color=TEAL, ls="--", lw=1.4)
f_cols = [TEAL if (0.80 <= v <= 1.25) else CORAL for v in fl_dir]
ax1.barh(yf, fl_dir, color=f_cols, height=0.58, edgecolor="white")
for i, v in enumerate(fl_dir):
    ax1.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=6.7, fontweight="bold", color=f_cols[i])
ax1.set_yticks(yf); ax1.set_yticklabels(fl_labels, fontsize=7.0, fontweight="bold")
ax1.set_xlim(0, 1.52); ax1.set_xlabel("Disparate Impact Ratio (vs. Reference Group)")
ax1.set_title(f"A. Selection-Rate Parity Check (t = {tc:.2f})", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.7); ax1.grid(True, axis="x")

# B. Flag Rate vs Actual Attrition Rate across groups
xf = np.arange(len(df_fair)); wf = 0.36
ax2.bar(xf - wf/2, df_fair["actual_attr_pct"], width=wf, color=NAVY, label="Actual Test Attrition %")
ax2.bar(xf + wf/2, df_fair["flag_rate_pct"], width=wf, color=CORAL, label=f"Model Flag Rate % (t={tc:.2f})")
ax2.set_xticks(xf)
ax2.set_xticklabels([f"{r['group']}\n(n={int(r['n'])})" for _, r in df_fair.iterrows()], fontsize=6.3, fontweight="bold", rotation=18, ha="right")
ax2.set_ylim(0, 80); ax2.set_ylabel("Percentage (%)")
ax2.set_title("B. Model Flag Rate Tracks Underlying Risk Across Groups", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); ax2.grid(True, axis="y")

fig.suptitle("Algorithmic Fairness Audit: Gender Passes 4/5ths Rule; Age Gradient Reflects Early-Career Risk", fontsize=12.2, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Gender excluded from model inputs (Female DIR = 0.813, Recall = 0.947 vs Male 0.893). Lower DIR for ages 40–60 mirrors lower attrition (2.5%–7.9%).", ha="center", fontsize=7.8, color=SLATE)
add_footer(fig, "Source: tables/fairness_audit.csv (Test n = 294). Ethical policy: use flags solely for supportive stay interviews, never punitive action. Author: Rajapandi D.")
plt.subplots_adjust(left=0.11, right=0.97, top=0.81, bottom=0.22)
fig.savefig("figures/fig09_fairness_audit.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# ==============================================================================
# FIG 10: Error Analysis Cohort Profile & Stay-Interview Business ROI Matrix
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.28})
fig.patch.set_facecolor("white")

ea_ord = ["TP (Caught Leaver)", "FP (Supportive Check)", "FN (Missed Leaver)", "TN (Correct Stay)"]
ea_p = df_ea.set_index("quadrant").loc[ea_ord]
xe = np.arange(4); we = 0.26
# Plot normalized 0-100 scale metrics side-by-side: OverTime %, SatIndex*25, Mean Prob*100
ax1.bar(xe - we, ea_p["ot_pct"], width=we*0.92, color=CORAL, label="OverTime Share (%)")
ax1.bar(xe, ea_p["avg_sat_idx"] * 25.0, width=we*0.92, color=TEAL, label="Sat. Index × 25 (0–100)")
ax1.bar(xe + we, ea_p["mean_prob"] * 100.0, width=we*0.92, color=NAVY, label="Mean Pred. Prob. (%)")
for i in range(4):
    ax1.text(i - we, ea_p["ot_pct"].iloc[i] + 1.5, f"{ea_p['ot_pct'].iloc[i]:.0f}%", ha="center", fontsize=6.1, fontweight="bold", color=CORAL)
    ax1.text(i, ea_p["avg_sat_idx"].iloc[i]*25 + 1.5, f"{ea_p['avg_sat_idx'].iloc[i]:.2f}", ha="center", fontsize=6.0, fontweight="bold", color=TEAL)
    ax1.text(i + we, ea_p["mean_prob"].iloc[i]*100 + 1.5, f"{ea_p['mean_prob'].iloc[i]*100:.0f}%", ha="center", fontsize=6.0, fontweight="bold", color=NAVY)
ax1.set_xticks(xe); ax1.set_xticklabels([f"{q.split(' (')[0]}\n({q.split('(')[1].rstrip(')')}\nn={int(ea_p['n'].iloc[i])})" for i, q in enumerate(ea_ord)], fontsize=6.6, fontweight="bold")
ax1.set_ylim(0, 95); ax1.set_ylabel("Scale (%, or SatIdx × 25)")
ax1.set_title(f"A. Error Analysis Profiles (Test, t = {tc:.2f})", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4); ax1.grid(True, axis="y")

# B. ROI Heatmap ($20k / $28k / $40k replacement cost x 15% / 25% / 35% save rate)
piv_roi = df_roi.pivot(index="repl_cost_k", columns="save_rate_pct", values="net_benefit_k")
piv_pct = df_roi.pivot(index="repl_cost_k", columns="save_rate_pct", values="roi_pct")
im = ax2.imshow(piv_roi.values, cmap="YlGn", aspect="auto", vmin=0, vmax=2600)
ax2.set_xticks(range(3)); ax2.set_xticklabels([f"{c}% Saved" for c in piv_roi.columns], fontweight="bold")
ax2.set_yticks(range(3)); ax2.set_yticklabels([f"${r}k / Exit" for r in piv_roi.index], fontweight="bold")
for r_i in range(3):
    for c_i in range(3):
        nv = piv_roi.values[r_i, c_i]; rp = piv_pct.values[r_i, c_i]
        ax2.text(c_i, r_i, f"+${nv:,.0f}k\n({rp:.0f}% ROI)", ha="center", va="center", fontsize=8.0, fontweight="bold",
                 color="white" if nv > 1400 else NAVY)
cb = plt.colorbar(im, ax=ax2, shrink=0.84, pad=0.03); cb.set_label("Net Annual Benefit ($k)", fontsize=7.3)
ax2.set_xlabel("Share of Flagged True Leavers Retained")
ax2.set_ylabel("Employee Replacement Cost")
ax2.set_title("B. Illustrative Stay-Interview ROI (Scaled to 1,470 Staff)", color=NAVY, loc="left", pad=8)

fig.suptitle("Error Diagnostics & Business Case: Supportive Stay Interviews Deliver Strong Expected ROI", fontsize=12.2, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Only 4 test leavers missed (high SatIdx 3.06/4). At $28k replacement & 25% save rate, est. net benefit ≈ +$980k/yr (187% ROI; illustrative).", ha="center", fontsize=7.8, color=SLATE)
add_footer(fig, "Source: tables/error_analysis_summary.csv & tables/business_roi_matrix.csv (assumes $650 check-in + $1,850 retention perk). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.96, top=0.81, bottom=0.17)
fig.savefig("figures/fig10_error_analysis_and_roi.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

print("Generated figures:", len(os.listdir("figures")), sorted(os.listdir("figures")))
