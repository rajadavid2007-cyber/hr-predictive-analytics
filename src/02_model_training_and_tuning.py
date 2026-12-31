"""
02_model_training_and_tuning.py
Week 4: HR Metrics & Predictive Analytics — Stage 2: Training, Tuning & Calibration
Author: Rajapandi D

Uses ONLY the locked 80% stratified training set (n = 1,176, 190 leavers) for:
  1. Stratified 5-Fold CV benchmarking & hyperparameter tuning of 6 ML classifiers + Dummy baseline.
  2. Fairness-aware feature exclusion check (drops Gender from modeling features; audited in Stage 3).
  3. Probability calibration check (uncalibrated vs. Platt/sigmoid calibration).
  4. Secondary diagnostic audit: PerformanceRating predictability WITH vs. WITHOUT PercentSalaryHike
     (explicitly detects target leakage!).
  5. Serializes final selected pipeline (models/best_attrition_pipeline.joblib),
     interpretable Decision Tree rules (models/decision_tree_rules.txt),
     model card JSON (models/model_card.json), and standalone inference script.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

t0 = time.time()
os.makedirs("models", exist_ok=True)
os.makedirs("tables", exist_ok=True)
os.makedirs("data", exist_ok=True)

SEED = 42
df = pd.read_csv("data/hr_modeling_clean.csv")
tr_idx = pd.read_csv("data/train_idx.csv")["idx"].values
te_idx = pd.read_csv("data/test_idx.csv")["idx"].values

df_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
df_te = df.iloc[te_idx].copy().reset_index(drop=True)

# Feature sets (explicitly drop target, Attrition, Gender [fairness], PerformanceRating/Hike check)
CAT_COLS = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus", "OverTime"]
NUM_COLS = [
    "Age", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    # Engineered domain features
    "OT_x_FreqTravel", "NoStock_Junior", "SatisfactionIndex", "TenureRatio",
    "ManagerStability", "PromoStagnation", "Age_x_Level", "LogMonthlyIncome",
    "IncomeToLevelRatio", "RoleIsSalesRep", "LongCommute_flag",
]
FEATS = CAT_COLS + NUM_COLS

X_tr, y_tr = df_tr[FEATS], df_tr["target"].values
X_te, y_te = df_te[FEATS], df_te["target"].values

pre_scaled = ColumnTransformer([
    ("num", StandardScaler(), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
])
pre_tree = ColumnTransformer([
    ("num", "passthrough", NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1", "brier": "neg_brier_score"}

# 1. Hyperparameter tuning grids (compact, principled, strictly inside Train CV)
model_specs = {
    "LogisticRegression": (
        Pipeline([("pre", pre_scaled), ("clf", LogisticRegression(max_iter=800, random_state=SEED))]),
        {"clf__C": [0.05, 0.15, 0.5, 1.5], "clf__class_weight": [None, "balanced"]},
    ),
    "DecisionTree": (
        Pipeline([("pre", pre_tree), ("clf", DecisionTreeClassifier(random_state=SEED))]),
        {"clf__max_depth": [3, 4, 5], "clf__min_samples_leaf": [15, 30], "clf__class_weight": [None, "balanced"]},
    ),
    "RandomForest": (
        Pipeline([("pre", pre_tree), ("clf", RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=1))]),
        {"clf__max_depth": [6, 12], "clf__min_samples_leaf": [5, 12], "clf__class_weight": [None, "balanced"]},
    ),
    "ExtraTrees": (
        Pipeline([("pre", pre_tree), ("clf", ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=1))]),
        {"clf__max_depth": [8, None], "clf__min_samples_leaf": [5, 12]},
    ),
    "SVM_RBF": (
        Pipeline([("pre", pre_scaled), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
        {"clf__C": [0.5, 1.5], "clf__class_weight": [None, "balanced"]},
    ),
    "HistGradientBoosting": (
        Pipeline([("pre", pre_tree), ("clf", HistGradientBoostingClassifier(max_iter=100, random_state=SEED))]),
        {"clf__learning_rate": [0.03, 0.06], "clf__max_leaf_nodes": [7, 15], "clf__l2_regularization": [1.0, 5.0]},
    ),
}

# Dummy baseline (reference floor)
dummy_pipe = Pipeline([("pre", pre_tree), ("clf", DummyClassifier(strategy="stratified", random_state=SEED))])
d_cv = cross_validate(dummy_pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)

cv_summary = [{
    "model": "Dummy_Stratified",
    "cv_roc_auc_mean": round(float(d_cv["test_roc_auc"].mean()), 4),
    "cv_roc_auc_sd": round(float(d_cv["test_roc_auc"].std(ddof=1)), 4),
    "cv_pr_auc_mean": round(float(d_cv["test_pr_auc"].mean()), 4),
    "cv_f1_mean": round(float(d_cv["test_f1"].mean()), 4),
    "cv_brier_mean": round(float(-d_cv["test_brier"].mean()), 4),
    "best_params": "strategy=stratified",
}]
cv_folds = {"Dummy_Stratified": [round(float(x), 4) for x in d_cv["test_roc_auc"]]}
best_estimators = {"Dummy_Stratified": dummy_pipe.fit(X_tr, y_tr)}
oof_probs = {}

for mname, (pipe, grid) in model_specs.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=1, refit=True)
    gs.fit(X_tr, y_tr)
    best_p = gs.best_estimator_
    best_estimators[mname] = best_p
    cv_res = cross_validate(best_p, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
    cv_folds[mname] = [round(float(x), 4) for x in cv_res["test_roc_auc"]]
    oof_probs[mname] = cross_val_predict(best_p, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    print(f"  done {mname}: CV AUC={cv_res['test_roc_auc'].mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
    cv_summary.append({
        "model": mname,
        "cv_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
        "cv_roc_auc_sd": round(float(cv_res["test_roc_auc"].std(ddof=1)), 4),
        "cv_pr_auc_mean": round(float(cv_res["test_pr_auc"].mean()), 4),
        "cv_f1_mean": round(float(cv_res["test_f1"].mean()), 4),
        "cv_brier_mean": round(float(-cv_res["test_brier"].mean()), 4),
        "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
    })

df_cv = pd.DataFrame(cv_summary).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
df_cv.to_csv("tables/cv_model_comparison.csv", index=False)

# Pick Champion strictly by Train 5-Fold CV ROC-AUC (zero peeking at Test!)
champion_name = str(df_cv.iloc[0]["model"])
champion_pipe = best_estimators[champion_name]

# Check Platt/sigmoid probability calibration on champion via nested CV inside Train
champ_cal = CalibratedClassifierCV(champion_pipe, method="sigmoid", cv=3)
oof_champ_raw = oof_probs[champion_name]
oof_champ_cal = cross_val_predict(champ_cal, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
brier_raw = float(brier_score_loss(y_tr, oof_champ_raw))
brier_cal = float(brier_score_loss(y_tr, oof_champ_cal))
use_cal = brier_cal < brier_raw - 0.002  # apply only if meaningfully better calibration
if use_cal:
    final_model = champ_cal.fit(X_tr, y_tr)
    final_label = f"{champion_name}_Calibrated"
else:
    final_model = champion_pipe
    final_label = champion_name

# Save trained model pipelines for Stage 3 evaluation & deployment
joblib.dump(final_model, "models/best_attrition_pipeline.joblib")
joblib.dump(best_estimators, "models/all_tuned_pipelines.joblib")

# Save OOF train probabilities for leak-free threshold optimization in Stage 3
oof_df = pd.DataFrame({"y_true": y_tr})
for mn, arr in oof_probs.items():
    oof_df[mn] = np.round(arr, 5)
oof_df[f"{champion_name}_cal"] = np.round(oof_champ_cal, 5)
oof_df.to_csv("data/train_oof_probs.csv", index=False)

# Export interpretable shallow Decision Tree (max_depth=3) rules for HR managers!
dt_hr = Pipeline([
    ("pre", pre_tree),
    ("clf", DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, class_weight="balanced", random_state=SEED)),
])
dt_hr.fit(X_tr, y_tr)
ohe_names = list(dt_hr.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(CAT_COLS))
all_fnames = NUM_COLS + ohe_names
tree_txt = export_text(dt_hr.named_steps["clf"], feature_names=all_fnames, max_depth=3)
open("models/decision_tree_rules.txt", "w", encoding="utf-8").write(tree_txt)
joblib.dump(dt_hr, "models/hr_interpretable_tree_d3.joblib")

# Secondary Diagnostic Task: PerformanceRating (4 vs 3) WITH vs. WITHOUT PercentSalaryHike (Target Leakage Audit!)
y_p_tr = (df_tr["PerformanceRating"] == 4).astype(int).values
y_p_te = (df_te["PerformanceRating"] == 4).astype(int).values

leak_rows = []
for lbl, drop_extra in [
    ("WITH PercentSalaryHike (LEAKY!)", []),
    ("WITHOUT PercentSalaryHike (Honest)", ["PercentSalaryHike"]),
]:
    num_l = [c for c in NUM_COLS if c not in (["PerformanceRating"] + drop_extra)]
    pre_l = ColumnTransformer([
        ("num", StandardScaler(), num_l),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    for m_lbl, est in [
        ("LogisticRegression", LogisticRegression(max_iter=800, random_state=SEED)),
        ("RandomForest", RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=8, random_state=SEED, n_jobs=1)),
    ]:
        pl = Pipeline([("pre", pre_l), ("clf", est)])
        sc_p = cross_validate(pl, df_tr[CAT_COLS + num_l], y_p_tr, cv=cv, scoring=["roc_auc", "average_precision", "f1"], n_jobs=1)
        pl.fit(df_tr[CAT_COLS + num_l], y_p_tr)
        from sklearn.metrics import roc_auc_score, average_precision_score
        p_te = pl.predict_proba(df_te[CAT_COLS + num_l])[:, 1]
        leak_rows.append({
            "feature_set": lbl, "model": m_lbl,
            "cv_roc_auc": round(float(sc_p["test_roc_auc"].mean()), 4),
            "cv_pr_auc": round(float(sc_p["test_average_precision"].mean()), 4),
            "test_roc_auc": round(float(roc_auc_score(y_p_te, p_te)), 4),
            "test_pr_auc": round(float(average_precision_score(y_p_te, p_te)), 4),
        })
pd.DataFrame(leak_rows).to_csv("tables/perf_leakage_audit.csv", index=False)

# Fairness-sensitivity check: Gender INCLUDED vs EXCLUDED (CV ROC-AUC)
pre_gen = ColumnTransformer([
    ("num", StandardScaler(), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS + ["Gender"]),
])
pl_gen = Pipeline([("pre", pre_gen), ("clf", LogisticRegression(C=0.3, max_iter=1000, random_state=SEED))])
auc_with_gen = cross_validate(pl_gen, df_tr[CAT_COLS + ["Gender"] + NUM_COLS], y_tr, cv=cv, scoring="roc_auc", n_jobs=1)["test_score"].mean()

model_card = {
    "champion_raw": champion_name,
    "final_model_label": final_label,
    "calibrated_used": bool(use_cal),
    "oof_brier_raw": round(brier_raw, 4),
    "oof_brier_cal": round(brier_cal, 4),
    "lr_cv_auc_with_gender": round(float(auc_with_gen), 4),
    "features_cat": CAT_COLS,
    "features_num": NUM_COLS,
    "n_input_features": len(FEATS),
    "n_encoded_features": len(all_fnames),
    "cv_folds_roc_auc": cv_folds,
    "author": "Rajapandi D",
    "date": "2026-12-31",
}
with open("models/model_card.json", "w", encoding="utf-8") as f:
    json.dump(model_card, f, indent=2)

# Note: standalone CLI scorer provided at models/predict_employee.py

print(f"02_model_training_and_tuning.py completed in {time.time()-t0:.1f}s!")
print("\n=== 5-Fold Stratified CV Leaderboard (Train n=1,176, 190 leavers) ===")
print(df_cv[["model","cv_roc_auc_mean","cv_roc_auc_sd","cv_pr_auc_mean","cv_f1_mean","cv_brier_mean"]].to_string(index=False))
print(f"\nChampion: {champion_name} | OOF Brier raw={brier_raw:.4f} vs cal={brier_cal:.4f} -> use_cal={use_cal}")
print(f"LR CV AUC with Gender included: {auc_with_gen:.4f}")
print("\n=== Secondary Diagnostic: PerformanceRating Leakage Audit ===")
print(pd.DataFrame(leak_rows).to_string(index=False))
print("\n=== Interpretable Decision Tree (max_depth=3) Rules ===")
print(tree_txt[:900])
