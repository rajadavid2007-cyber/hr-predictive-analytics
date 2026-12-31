# HR Metrics & Predictive Analytics: Employee Attrition & Leakage Audit

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Verified%20%26%20Reproducible-2ea44f?style=flat-square)
![Effort](https://img.shields.io/badge/Effort-33.5%20Hours-0A66C2?style=flat-square)
![Fairness](https://img.shields.io/badge/Audit-4%2F5ths%20Rule%20%26%20Leakage%20Checked-1B365D?style=flat-square)

| Field | Details |
| :--- | :--- |
| **Author** | Rajapandi D. — B.E. CSE (2025–2029), Agni College of Technology, Chennai |
| **Program** | HR Data Analyst Internship (33.5 hrs documented effort) |
| **Report Date** | December 31, 2026 |
| **Primary Deliverable** | [HR_Metrics_and_Predictive_Analytics_Report.docx](deliverables/HR_Metrics_and_Predictive_Analytics_Report.docx) |
| **Dataset & Provenance** | Calibrated IBM HR synthetic twin (`seed=42`, *n* = 1,470, 35 cols, 237 leavers = 16.12%; SHA-256: `98c585f883624e1e`) + [download_data.py](src/download_data.py) drop-in loader for verbatim public CSV |
| **Evaluation Split** | Stratified 80/20 locked prior to tuning: 1,176 Train (190 leavers) / 294 Test (47 leavers) |
| **Model Artifacts** | [best_attrition_pipeline.joblib](models/best_attrition_pipeline.joblib) • [predict_employee.py](models/predict_employee.py) • [decision_tree_rules.txt](models/decision_tree_rules.txt) |

---

## Overview

End-to-end, leak-free Python machine learning pipeline for employee attrition prediction and appraisal target-leakage auditing. Designed around ~5.2:1 class imbalance (16.12% attrition), the workflow prioritizes ranking quality (ROC-AUC / PR-AUC), probability calibration (Brier loss), cost-sensitive cutoff selection, human interpretability, fairness auditing, and serialized `joblib` deployment—strictly intended to guide voluntary, supportive stay interviews rather than punitive HR decisions.

## Key Highlights

* **Champion Model (No Test Peeking):** Across 6 tuned classifiers benchmarked via 5-fold stratified CV on 1,176 training rows (with `Gender` excluded), **L2 `LogisticRegression` (`C = 0.05`)** ranks #1 at CV ROC-AUC **0.8368 ± 0.0394** (PR-AUC 0.5088; Brier 0.1047) and generalizes to untouched Test ROC-AUC **0.8507**, PR-AUC **0.5308** (~3.3× the 16.0% prevalence floor), and Brier **0.1021**—ahead of `SVM_RBF` (0.8252), `RandomForest` (0.8072), `HistGradientBoosting` (0.8062), `ExtraTrees` (0.7866), and `DecisionTree` (0.7238). Top-10% lift reaches **3.24×** (31.9% in the summary benchmark; D10 `n = 30` captures 16/47 = 34.0% of test leavers).
* **Cost-Sensitive Thresholding (Train OOF):** Under illustrative economics ($28k replacement cost vs. $2.5k supportive check-in/perk), shifting `t` from `0.50 → 0.11` raises holdout recall from **25.5% (12/47) to 91.5% (43/47)** and lowers expected test error cost from **$1,000.0k to $332.0k**. F1-optimal (`t = 0.28`, 63.8% recall) and Youden J (`t = 0.21`, 70.2% recall) offer lighter manager review loads.
* **PerformanceRating Leakage Audit:** Predicting Rating 4 vs. 3 (Ratings 1–2 do not occur in the dataset) *with* post-hoc `PercentSalaryHike` produces inflated AUC **0.9998–1.0000** due to non-overlapping hike brackets (11–19% vs. 20–25%); removing it drops honest Test ROC-AUC to **0.5109 (LR) – 0.6072 (RF)**.
* **Fairness Audit (Four-Fifths Rule at `t = 0.11`):** Excluding `Gender` keeps Female Disparate Impact Ratio at **0.813** (within the 0.80–1.25 parity band; recall **0.947** vs. Male 0.893) with virtually unchanged CV AUC (0.8368 vs. 0.8365). Lower flag rates in AgeBands 40–49 (DIR 0.511) and 50–60 (0.126) mirror lower actual attrition (7.9% and 2.5% vs. 25.5% in 18–29).
* **Illustrative Stay-Interview ROI:** Scaled 5× to 1,470 employees at $28k replacement cost and a 25% save rate, supportive check-ins indicate roughly **+$979.8k** net annual benefit (~187% ROI; range +$417.6k to +$1,542.0k across 15%–35% save rates).

---

## Screenshots & Evidence Links

All 10 figures are rendered at 200 DPI using colorblind-safe Okabe-Ito-aligned palettes.

| Preview | Direct Link | Description |
| :---: | :--- | :--- |
| ![Data Prep and Features](figures/fig01_data_prep_and_features.png) | [fig01_data_prep_and_features.png](figures/fig01_data_prep_and_features.png) | Stratified 80/20 split balance, skewed `MonthlyIncome` distribution, and engineered HR feature separation. |
| ![CV Model Comparison](figures/fig02_cv_model_comparison.png) | [fig02_cv_model_comparison.png](figures/fig02_cv_model_comparison.png) | 5-fold CV ROC-AUC boxplots across 6 tuned classifiers + Dummy baseline vs. untouched Test ROC-AUC & PR-AUC. |
| ![ROC and PR Curves](figures/fig03_roc_and_pr_curves.png) | [fig03_roc_and_pr_curves.png](figures/fig03_roc_and_pr_curves.png) | Holdout test ROC and Precision–Recall curves against the 16.0% prevalence floor. |
| ![Threshold and Confusion Matrices](figures/fig04_threshold_and_confusion_matrices.png) | [fig04_threshold_and_confusion_matrices.png](figures/fig04_threshold_and_confusion_matrices.png) | Train OOF threshold sweep (`$28k FN / $2.5k FP`) and Test Confusion Matrices at `t = 0.50` vs. `t = 0.11`. |
| ![Calibration and Gains](figures/fig05_calibration_and_gains.png) | [fig05_calibration_and_gains.png](figures/fig05_calibration_and_gains.png) | 8-bin probability calibration curve (Brier 0.1021) and Test Cumulative Gains (Top 20% = 61.7% of leavers). |
| ![Feature Importance and ORs](figures/fig06_feature_importance_and_ors.png) | [fig06_feature_importance_and_ors.png](figures/fig06_feature_importance_and_ors.png) | Top 12 test permutation importances (±1 SD, 15 reps) paired with log-scale adjusted odds ratios. |
| ![Decision Tree and PDP](figures/fig07_decision_tree_and_pdp.png) | [fig07_decision_tree_and_pdp.png](figures/fig07_decision_tree_and_pdp.png) | Shallow balanced HR Decision Tree (`max_depth = 3`) and 1D Partial Dependence Curves for key drivers. |
| ![Performance Leakage Audit](figures/fig08_performance_leakage_audit.png) | [fig08_performance_leakage_audit.png](figures/fig08_performance_leakage_audit.png) | Target-leakage trap comparing `WITH PercentSalaryHike` (~1.00 AUC) vs. `WITHOUT` (0.511–0.607 honest AUC). |
| ![Fairness Audit](figures/fig09_fairness_audit.png) | [fig09_fairness_audit.png](figures/fig09_fairness_audit.png) | Disparate Impact Ratio against the 0.80–1.25 four-fifths band and actual attrition vs. model flag rates. |
| ![Error Analysis and ROI](figures/fig10_error_analysis_and_roi.png) | [fig10_error_analysis_and_roi.png](figures/fig10_error_analysis_and_roi.png) | TP/FP/FN/TN cohort profiles (`t = 0.11`) and illustrative annualized stay-interview ROI matrix. |

---

## Evidence, Models & Repository Structure

* **Deliverable & Config:** [deliverables/HR_Metrics_and_Predictive_Analytics_Report.docx](deliverables/HR_Metrics_and_Predictive_Analytics_Report.docx) | [requirements.txt](requirements.txt) | [.gitignore](.gitignore)
* **Scripts (`src/` — 5 files):** [01_data_preparation.py](src/01_data_preparation.py) | [02_model_training_and_tuning.py](src/02_model_training_and_tuning.py) | [03_evaluation_and_fairness.py](src/03_evaluation_and_fairness.py) | [04_generate_visualizations.py](src/04_generate_visualizations.py) | [download_data.py](src/download_data.py)
* **Models & CLI (`models/` — 6 files):** [best_attrition_pipeline.joblib](models/best_attrition_pipeline.joblib) | [all_tuned_pipelines.joblib](models/all_tuned_pipelines.joblib) | [hr_interpretable_tree_d3.joblib](models/hr_interpretable_tree_d3.joblib) | [decision_tree_rules.txt](models/decision_tree_rules.txt) | [model_card.json](models/model_card.json) | [predict_employee.py](models/predict_employee.py)
* **Tables (`tables/` — 13 CSVs):** [business_roi_matrix.csv](tables/business_roi_matrix.csv) | [cv_model_comparison.csv](tables/cv_model_comparison.csv) | [data_audit.csv](tables/data_audit.csv) | [error_analysis_summary.csv](tables/error_analysis_summary.csv) | [fairness_audit.csv](tables/fairness_audit.csv) | [feature_engineering_summary.csv](tables/feature_engineering_summary.csv) | [logistic_adjusted_ors.csv](tables/logistic_adjusted_ors.csv) | [perf_leakage_audit.csv](tables/perf_leakage_audit.csv) | [permutation_importance.csv](tables/permutation_importance.csv) | [test_gains_deciles.csv](tables/test_gains_deciles.csv) | [test_model_comparison.csv](tables/test_model_comparison.csv) | [threshold_comparison_test.csv](tables/threshold_comparison_test.csv) | [threshold_sweep_oof.csv](tables/threshold_sweep_oof.csv)
* **Data (`data/` — 8 files):** [eval_bundle.json](data/eval_bundle.json) | [hr_attrition_calibrated.csv](data/hr_attrition_calibrated.csv) | [hr_modeling_clean.csv](data/hr_modeling_clean.csv) | [prep_meta.json](data/prep_meta.json) | [test_idx.csv](data/test_idx.csv) | [test_predictions.csv](data/test_predictions.csv) | [train_idx.csv](data/train_idx.csv) | [train_oof_probs.csv](data/train_oof_probs.csv)

## Reproducibility & CLI Scoring

```bash
pip install -r requirements.txt
# Optional: fetch the verbatim public IBM HR CSV before Stage 1
python src/download_data.py

python src/01_data_preparation.py
python src/02_model_training_and_tuning.py
python src/03_evaluation_and_fairness.py
python src/04_generate_visualizations.py

# Score employees (predict_employee.py defaults to --threshold 0.20; pass 0.11 for HR Cost-Optimal)
python models/predict_employee.py --input data/hr_modeling_clean.csv --output predictions.csv --threshold 0.11
```

## Scope, Ethics & Limitations

* **Synthetic Twin Provenance:** Modeling runs on a seed-locked synthetic twin (`seed=42`) calibrated to verified IBM HR Analytics marginals (`MonthlyIncome`–`JobLevel` ρ = 0.925, non-overlapping Rating 3/4 hikes 11–19% vs. 20–25%). Running `src/download_data.py` locally swaps in the verbatim public CSV with no code edits.
* **Cross-Sectional Limits & Unobserved Triggers:** Without hire/exit timestamps, findings capture association rather than proven causation. Unobserved factors (competing offers, relocation, family events) likely drive missed leavers—the 4 FN test rows show higher `SatisfactionIndex` (3.06/4 vs. 2.43 for TP) and shorter commutes (8.5 vs. 12.0 km).
* **Fairness & Ethical Use:** Probability flags and risk tiers are intended strictly for voluntary, supportive stay interviews and workload relief—not hiring rejection, pay cuts, promotion blocks, or termination decisions. Divergence in AgeBands 40–60 and Single staff should be monitored regularly on real internal HRIS data.
* **Illustrative Economics & Runtime Notes:** Dollar costs ($28k FN / $2.5k FP / $650 check-in / $1,850 retention perk) and ROI figures (~+$979.8k at 25% save rate) are illustrative assumptions pending internal calibration. Serialized `.joblib` pipelines require matching `scikit-learn`/`joblib` versions from `requirements.txt`.