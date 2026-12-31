"""
03_evaluation_and_fairness.py
Week 4: HR Metrics & Predictive Analytics — Stage 3: Evaluation, Interpretability,
Fairness Audit & Business ROI Simulation
Author: Rajapandi D
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

SEED = 42
df = pd.read_csv("data/hr_modeling_clean.csv")
tr_idx = pd.read_csv("data/train_idx.csv")["idx"].values
te_idx = pd.read_csv("data/test_idx.csv")["idx"].values
df_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
df_te = df.iloc[te_idx].copy().reset_index(drop=True)

card = json.load(open("models/model_card.json", encoding="utf-8"))
CAT_COLS = card["features_cat"]
NUM_COLS = card["features_num"]
FEATS = CAT_COLS + NUM_COLS
champion_name = card["champion_raw"]

X_te, y_te = df_te[FEATS], df_te["target"].values
oof = pd.read_csv("data/train_oof_probs.csv")
y_oof = oof["y_true"].values

all_pipes = joblib.load("models/all_tuned_pipelines.joblib")
final_model = joblib.load("models/best_attrition_pipeline.joblib")

test_rows, roc_curves, pr_curves = [], {}, {}
test_probs_df = pd.DataFrame({"y_true": y_te})

for mn, pipe in all_pipes.items():
    p_te = pipe.predict_proba(X_te)[:, 1]
    test_probs_df[mn] = np.round(p_te, 5)
    pred50 = (p_te >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred50).ravel()
    spec = tn / max(1, tn + fp)
    k_top = max(1, int(round(0.10 * len(y_te))))
    order = np.argsort(-p_te)
    top_cap = y_te[order[:k_top]].sum() / max(1, y_te.sum()) * 100.0
    top_lift = (top_cap / 100.0) / (k_top / len(y_te))

    fpr, tpr, _ = roc_curve(y_te, p_te)
    prec_c, rec_c, _ = precision_recall_curve(y_te, p_te)
    roc_curves[mn] = {"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(x), 4) for x in tpr]}
    step = max(1, len(rec_c) // 80)
    pr_curves[mn] = {"rec": [round(float(x), 4) for x in rec_c[::step]], "prec": [round(float(x), 4) for x in prec_c[::step]]}

    test_rows.append({
        "model": mn,
        "test_roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
        "test_pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
        "f1_t50": round(float(f1_score(y_te, pred50)), 4),
        "prec_t50": round(float(precision_score(y_te, pred50, zero_division=0)), 4),
        "rec_t50": round(float(recall_score(y_te, pred50)), 4),
        "spec_t50": round(float(spec), 4),
        "bal_acc_t50": round(float(balanced_accuracy_score(y_te, pred50)), 4),
        "brier": round(float(brier_score_loss(y_te, p_te)), 4),
        "log_loss": round(float(log_loss(y_te, np.clip(p_te, 1e-6, 1 - 1e-6))), 4),
        "top10_capture_pct": round(float(top_cap), 1),
        "top10_lift": round(float(top_lift), 2),
    })

df_test_cmp = pd.DataFrame(test_rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
df_test_cmp.to_csv("tables/test_model_comparison.csv", index=False)

p_champ_oof = oof[f"{champion_name}_cal"].values if card["calibrated_used"] else oof[champion_name].values
p_champ_te = final_model.predict_proba(X_te)[:, 1]
test_probs_df["champion_final"] = np.round(p_champ_te, 5)
test_probs_df.to_csv("data/test_predictions.csv", index=False)

# Cost-sensitive threshold optimization strictly on TRAIN OOF probabilities
C_FN, C_FP = 28.0, 2.5  # $k replacement cost vs. stay-interview + retention touchpoint
ts = np.linspace(0.05, 0.75, 71)
thr_rows = []
for t in ts:
    pr = (p_champ_oof >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_oof, pr).ravel()
    thr_rows.append({
        "threshold": round(float(t), 2),
        "precision": round(float(precision_score(y_oof, pr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_oof, pr)), 4),
        "f1": round(float(f1_score(y_oof, pr, zero_division=0)), 4),
        "youden_j": round(float(recall_score(y_oof, pr) + tn / max(1, tn + fp) - 1.0), 4),
        "flag_pct": round(float(pr.mean() * 100.0), 1),
        "expected_cost_k": round(float(fn * C_FN + fp * C_FP), 1),
    })
df_thr = pd.DataFrame(thr_rows)
df_thr.to_csv("tables/threshold_sweep_oof.csv", index=False)

t_f1   = float(df_thr.loc[df_thr["f1"].idxmax(), "threshold"])
t_youd = float(df_thr.loc[df_thr["youden_j"].idxmax(), "threshold"])
t_cost = float(df_thr.loc[df_thr["expected_cost_k"].idxmin(), "threshold"])

def score_at_thr(lbl, t):
    pr = (p_champ_te >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pr).ravel()
    return {
        "policy": lbl, "threshold": t,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "flagged_n": int(tp + fp), "flag_pct": round(float(pr.mean() * 100), 1),
        "precision": round(float(precision_score(y_te, pr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pr)), 4),
        "specificity": round(float(tn / max(1, tn + fp)), 4),
        "f1": round(float(f1_score(y_te, pr, zero_division=0)), 4),
        "bal_acc": round(float(balanced_accuracy_score(y_te, pr)), 4),
        "test_cost_k": round(float(fn * C_FN + fp * C_FP), 1),
    }

df_thr_cmp = pd.DataFrame([
    score_at_thr("Default (t = 0.50)", 0.50),
    score_at_thr("F1-Optimal (OOF)", t_f1),
    score_at_thr("Youden J-Optimal (OOF)", t_youd),
    score_at_thr("HR Cost-Optimal (OOF)", t_cost),
])
df_thr_cmp.to_csv("tables/threshold_comparison_test.csv", index=False)

# Calibration curve & decile gains on Test
prob_true_raw, prob_pred_raw = calibration_curve(y_te, all_pipes[champion_name].predict_proba(X_te)[:, 1], n_bins=8, strategy="quantile")
dec_df = pd.DataFrame({"y": y_te, "p": p_champ_te})
dec_df["decile"] = pd.qcut(dec_df["p"].rank(method="first"), 10, labels=list(range(1, 11))).astype(int)
gains = dec_df.groupby("decile").agg(n=("y", "count"), leavers=("y", "sum"), pred_pct=("p", lambda s: s.mean()*100), obs_pct=("y", lambda s: s.mean()*100)).reset_index()
gains = gains.sort_values("decile", ascending=False).reset_index(drop=True)
gains["cum_staff_pct"] = (gains["n"].cumsum() / len(y_te) * 100.0).round(1)
gains["cum_leavers_pct"] = (gains["leavers"].cumsum() / max(1, y_te.sum()) * 100.0).round(1)
gains.round(2).to_csv("tables/test_gains_deciles.csv", index=False)

# Permutation Importance on Test set (Champion)
pi = permutation_importance(final_model, X_te, y_te, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=1)
imp_df = pd.DataFrame({
    "feature": FEATS,
    "mean_auc_drop": np.round(pi.importances_mean, 5),
    "sd_auc_drop": np.round(pi.importances_std, 5),
}).sort_values("mean_auc_drop", ascending=False).reset_index(drop=True)
imp_df.to_csv("tables/permutation_importance.csv", index=False)

# Interpretable statsmodels Logistic Regression Adjusted ORs on TRAIN
smf_form = (
    "target ~ C(OverTime, Treatment('No')) + C(BusinessTravel, Treatment('Non-Travel')) + "
    "C(MaritalStatus, Treatment('Married')) + C(StockOptionLevel, Treatment(0)) + "
    "JobSatisfaction + EnvironmentSatisfaction + WorkLifeBalance + JobInvolvement + "
    "DistanceFromHome + NumCompaniesWorked + YearsSinceLastPromotion + "
    "YearsWithCurrManager + I(Age/10.0) + JobLevel"
)
sm_fit = smf.logit(smf_form, data=df_tr).fit(disp=0)
ci = sm_fit.conf_int()
or_rows = []
for k in sm_fit.params.index:
    if k == "Intercept": continue
    lbl = (k.replace("C(OverTime, Treatment('No'))[T.Yes]", "OverTime: Yes vs No")
            .replace("C(BusinessTravel, Treatment('Non-Travel'))[T.Travel_Frequently]", "Travel: Freq vs Non")
            .replace("C(BusinessTravel, Treatment('Non-Travel'))[T.Travel_Rarely]", "Travel: Rarely vs Non")
            .replace("C(MaritalStatus, Treatment('Married'))[T.Single]", "Marital: Single vs Married")
            .replace("C(MaritalStatus, Treatment('Married'))[T.Divorced]", "Marital: Divorced vs Married")
            .replace("C(StockOptionLevel, Treatment(0))[T.1]", "Stock Opt: 1 vs 0")
            .replace("C(StockOptionLevel, Treatment(0))[T.2]", "Stock Opt: 2 vs 0")
            .replace("C(StockOptionLevel, Treatment(0))[T.3]", "Stock Opt: 3 vs 0")
            .replace("I(Age / 10.0)", "Age (+10 yrs)"))
    or_rows.append({
        "factor": lbl, "adj_or": round(float(np.exp(sm_fit.params[k])), 3),
        "ci_lo": round(float(np.exp(ci.loc[k, 0])), 3), "ci_hi": round(float(np.exp(ci.loc[k, 1])), 3),
        "p_value": round(float(sm_fit.pvalues[k]), 5),
    })
pd.DataFrame(or_rows).sort_values("adj_or", ascending=False).to_csv("tables/logistic_adjusted_ors.csv", index=False)

# 1D Partial Dependence Curves on Test set
pdp_store = {}
for feat_p, grid_p in [
    ("Age", np.linspace(20, 58, 12)),
    ("JobLevel", [1, 2, 3, 4, 5]),
    ("JobSatisfaction", [1, 2, 3, 4]),
    ("OverTime", ["No", "Yes"]),
    ("DistanceFromHome", np.linspace(1, 29, 10)),
]:
    vals_m = []
    for gv in grid_p:
        Xc = X_te.copy()
        Xc[feat_p] = gv
        vals_m.append(round(float(final_model.predict_proba(Xc)[:, 1].mean() * 100.0), 2))
    pdp_store[feat_p] = {"grid": [str(g) if isinstance(g, str) else round(float(g), 1) for g in grid_p], "mean_prob_pct": vals_m}

# Algorithmic Fairness & Disparate-Impact Audit (at HR Cost-Optimal Cutoff!)
df_eval = df_te.copy()
df_eval["pred_prob"] = p_champ_te
df_eval["pred_flag"] = (p_champ_te >= t_cost).astype(int)
df_eval["AgeBand"] = pd.cut(df_eval["Age"], [17, 29, 39, 49, 65], labels=["18-29", "30-39", "40-49", "50-60"]).astype(str)

fair_rows = []
for attr_col, ref_grp in [("Gender", "Male"), ("AgeBand", "30-39"), ("MaritalStatus", "Married")]:
    ref_sel = float(df_eval[df_eval[attr_col] == ref_grp]["pred_flag"].mean())
    for grp_v, g in df_eval.groupby(attr_col):
        sel_r = float(g["pred_flag"].mean())
        pos = g[g["target"] == 1]; neg = g[g["target"] == 0]
        tpr = float(pos["pred_flag"].mean()) if len(pos) > 0 else np.nan
        fpr = float(neg["pred_flag"].mean()) if len(neg) > 0 else np.nan
        dir_ratio = sel_r / max(ref_sel, 1e-6)
        fair_rows.append({
            "attribute": attr_col, "group": grp_v, "n": int(len(g)), "actual_attr_pct": round(float(g["target"].mean()*100), 1),
            "flag_rate_pct": round(sel_r * 100.0, 1), "disparate_impact": round(dir_ratio, 3),
            "tpr_recall": round(tpr, 3) if not np.isnan(tpr) else None,
            "fpr": round(fpr, 3) if not np.isnan(fpr) else None,
            "note": "Reference" if grp_v == ref_grp else ("Check (<0.80 or >1.25)" if (dir_ratio < 0.80 or dir_ratio > 1.25) else "Within 4/5ths band"),
        })
pd.DataFrame(fair_rows).to_csv("tables/fairness_audit.csv", index=False)

# Error Analysis
def err_lbl(r):
    if r["target"] == 1 and r["pred_flag"] == 1: return "TP (Caught Leaver)"
    if r["target"] == 1 and r["pred_flag"] == 0: return "FN (Missed Leaver)"
    if r["target"] == 0 and r["pred_flag"] == 1: return "FP (Supportive Check)"
    return "TN (Correct Stay)"
df_eval["quadrant"] = df_eval.apply(err_lbl, axis=1)
ea = df_eval.groupby("quadrant").agg(
    n=("target", "count"),
    mean_prob=("pred_prob", lambda s: round(float(s.mean()), 3)),
    ot_pct=("OverTime_bin", lambda s: round(float(s.mean()*100), 1)),
    avg_job_lvl=("JobLevel", lambda s: round(float(s.mean()), 2)),
    avg_sat_idx=("SatisfactionIndex", lambda s: round(float(s.mean()), 2)),
    avg_income=("MonthlyIncome", lambda s: round(float(s.mean()), 0)),
    avg_dist=("DistanceFromHome", lambda s: round(float(s.mean()), 1)),
).reset_index()
ea.to_csv("tables/error_analysis_summary.csv", index=False)

# Business ROI Matrix (Scaled ×5 from Test n=294 to Full 1,470 Workforce)
roi_rows = []
pr_cost = (p_champ_te >= t_cost).astype(int)
tn_c, fp_c, fn_c, tp_c = confusion_matrix(y_te, pr_cost).ravel()
scale_f = 1470.0 / len(y_te)
tp_full, fp_full = tp_c * scale_f, fp_c * scale_f
for repl_k in [20, 28, 40]:
    for save_r in [0.15, 0.25, 0.35]:
        saved_emp = tp_full * save_r
        gross_saved = saved_emp * repl_k
        prog_cost = (tp_full + fp_full) * 0.65 + saved_emp * 1.85
        net_val = gross_saved - prog_cost
        roi_rows.append({
            "repl_cost_k": repl_k, "save_rate_pct": int(save_r * 100),
            "flagged_staff": int(round(tp_full + fp_full)),
            "est_saved_emp": round(saved_emp, 1),
            "gross_saved_k": round(gross_saved, 1),
            "program_cost_k": round(prog_cost, 1),
            "net_benefit_k": round(net_val, 1),
            "roi_pct": round(net_val / max(1.0, prog_cost) * 100.0, 0),
        })
pd.DataFrame(roi_rows).to_csv("tables/business_roi_matrix.csv", index=False)

eval_bundle = {
    "champion_name": champion_name,
    "final_label": card["final_model_label"],
    "thresholds": {"f1": t_f1, "youden": t_youd, "hr_cost": t_cost, "c_fn_k": C_FN, "c_fp_k": C_FP},
    "roc_curves": roc_curves,
    "pr_curves": pr_curves,
    "calib_raw": {"true": [round(float(x), 4) for x in prob_true_raw], "pred": [round(float(x), 4) for x in prob_pred_raw]},
    "pdp": pdp_store,
    "test_attrition_rate": round(float(y_te.mean()), 4),
}
with open("data/eval_bundle.json", "w", encoding="utf-8") as f:
    json.dump(eval_bundle, f, indent=2)

print("\n=== Test Set Leaderboard (Untouched Holdout n=294, 47 leavers) ===")
print(df_test_cmp[["model","test_roc_auc","test_pr_auc","f1_t50","rec_t50","brier","top10_capture_pct","top10_lift"]].to_string(index=False))
print(f"\n=== Threshold Comparison (Champion: {champion_name}) ===")
print(df_thr_cmp.to_string(index=False))
print("\n=== Top 8 Permutation Importances (Test ROC-AUC Drop) ===")
print(imp_df.head(8).to_string(index=False))
print("\n=== Fairness Audit (at HR Cost-Optimal Cutoff) ===")
print(pd.DataFrame(fair_rows).to_string(index=False))
print("\n=== Error Analysis ===")
print(ea.to_string(index=False))
print("\n=== Business ROI ($28k Replacement Cost, Full 1,470 Workforce) ===")
print(pd.DataFrame(roi_rows).query("repl_cost_k==28").to_string(index=False))
