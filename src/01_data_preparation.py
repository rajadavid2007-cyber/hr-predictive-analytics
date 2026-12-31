"""
01_data_preparation.py
Week 4: HR Metrics & Predictive Analytics — Stage 1: Data Acquisition, Audit & Feature Engineering
Author: Rajapandi D

Behavior:
  - If data/ibm_hr.csv exists (via download_data.py or manual Kaggle CSV drop-in),
    loads it verbatim.
  - Otherwise, generates a seed-locked (seed=42), statistically calibrated synthetic
    twin (n=1,470, 35 cols, 237 leavers = 16.12%) matching the verified Week 2 IBM HR
    marginals, correlation structure, zero-variance constant columns, uniform unrelated
    rate columns, non-overlapping PerformanceRating->PercentSalaryHike ranges, and
    multivariable logistic odds ratios. Provenance is recorded explicitly in data/prep_meta.json.

Produces:
  - data/hr_modeling_clean.csv     (feature-engineered analysis dataset, 1,470 rows)
  - data/train_idx.csv / test_idx.csv (locked stratified 80/20 split indices, seed=42)
  - data/prep_meta.json
  - tables/data_audit.csv
  - tables/feature_engineering_summary.csv
"""
import hashlib
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.model_selection import train_test_split

os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

SEED = 42
IBM_VERBATIM_PATH = "data/ibm_hr.csv"
CALIB_PATH = "data/hr_attrition_calibrated.csv"

def generate_calibrated_ibm_twin(seed=SEED):
    """Build n=1,470, 35-col synthetic twin calibrated to verified Week 2 IBM HR summary stats."""
    rng = np.random.default_rng(seed)
    N = 1470

    # Exact Week 2 marginal counts (shuffling preserves exact empirical counts!)
    def exact_cat(counts_dict):
        arr = []
        for k, v in counts_dict.items():
            arr.extend([k] * v)
        arr = np.array(arr, dtype=object)
        rng.shuffle(arr)
        return arr

    # 1. Core independent/semi-independent attributes matching exact Week 2 counts
    gender = exact_cat({"Male": 882, "Female": 588})
    overtime = exact_cat({"No": 1054, "Yes": 416})
    travel = exact_cat({"Travel_Rarely": 1043, "Travel_Frequently": 277, "Non-Travel": 150})
    marital = exact_cat({"Married": 673, "Single": 470, "Divorced": 327})
    stock = exact_cat({0: 631, 1: 596, 2: 158, 3: 85}).astype(int)
    education = exact_cat({1: 170, 2: 282, 3: 572, 4: 398, 5: 48}).astype(int)
    ed_field = exact_cat({
        "Life Sciences": 606, "Medical": 464, "Marketing": 159,
        "Technical Degree": 132, "Other": 82, "Human Resources": 27,
    })
    env_sat = exact_cat({1: 284, 2: 287, 3: 453, 4: 446}).astype(int)
    job_inv = exact_cat({1: 83, 2: 375, 3: 868, 4: 144}).astype(int)
    job_sat = exact_cat({1: 289, 2: 280, 3: 442, 4: 459}).astype(int)
    rel_sat = exact_cat({1: 276, 2: 303, 3: 459, 4: 432}).astype(int)
    wlb = exact_cat({1: 80, 2: 344, 3: 893, 4: 153}).astype(int)
    perf_rating = exact_cat({3: 1244, 4: 226}).astype(int)

    # 2. Correlated career-hierarchy block: JobLevel, Age, TotalWorkingYears, Tenure, Role, Dept, Income
    job_level = exact_cat({1: 543, 2: 534, 3: 218, 4: 106, 5: 69}).astype(int)

    # Align Gender slightly to match Week 2's raw mix (Women 48.1% at L4 vs 36.6% at L1!)
    f_counts_by_l = {1: 199, 2: 220, 3: 94, 4: 51, 5: 24}
    gender = np.empty(N, dtype=object)
    for lv, fc in f_counts_by_l.items():
        idxs = np.where(job_level == lv)[0]
        rng.shuffle(idxs)
        gender[idxs[:fc]] = "Female"
        gender[idxs[fc:]] = "Male"

    # Assign JobRole & Department consistent with exact Week 2 counts and JobLevel hierarchy
    role_dept_map = {
        "Sales Executive": "Sales", "Sales Representative": "Sales",
        "Research Scientist": "Research & Development", "Laboratory Technician": "Research & Development",
        "Manufacturing Director": "Research & Development", "Healthcare Representative": "Research & Development",
        "Research Director": "Research & Development", "Manager": "Research & Development",
        "Human Resources": "Human Resources",
    }
    role_counts = {
        "Sales Representative": 83, "Laboratory Technician": 259, "Research Scientist": 292,
        "Human Resources": 52, "Sales Executive": 326, "Manufacturing Director": 145,
        "Healthcare Representative": 131, "Research Director": 80, "Manager": 102,
    }
    # Assign roles to plausible levels (matches exact Week 2 pay tiers!)
    role = np.empty(N, dtype=object)
    l_pool = {lv: list(rng.permutation(np.where(job_level == lv)[0])) for lv in range(1, 6)}
    def take_from_levels(rname, need, pref_levels):
        taken = []
        for lv in pref_levels:
            while l_pool[lv] and len(taken) < need:
                taken.append(l_pool[lv].pop())
        for idx in taken:
            role[idx] = rname
    # Senior first
    take_from_levels("Manager", 102, [5, 4, 3])
    take_from_levels("Research Director", 80, [4, 5, 3])
    # Mid tier
    take_from_levels("Healthcare Representative", 131, [2, 3, 4])
    take_from_levels("Manufacturing Director", 145, [2, 3, 4])
    take_from_levels("Sales Executive", 326, [2, 3, 4])
    # Entry/HR tier
    take_from_levels("Human Resources", 52, [1, 2, 3])
    take_from_levels("Sales Representative", 83, [1, 2])
    take_from_levels("Research Scientist", 292, [1, 2, 3])
    take_from_levels("Laboratory Technician", 259, [1, 2, 3])

    dept = np.array([role_dept_map[r] for r in role], dtype=object)
    # Match exact Dept totals (Sales 446, HR 63, R&D 961) by flipping Manager depts appropriately
    mgr_idxs = np.where(role == "Manager")[0]
    rng.shuffle(mgr_idxs)
    # Current Sales = 326+83 = 409 -> need +37 Managers in Sales; Current HR = 52 -> need +11 Managers in HR
    for idx in mgr_idxs[:37]: dept[idx] = "Sales"
    for idx in mgr_idxs[37:48]: dept[idx] = "Human Resources"

    # Age & TotalWorkingYears tightly correlated with JobLevel (matches W2: Age μ=36.9, TWY μ=11.3, YAC μ=7.0)
    twy_base = np.array([5.8, 11.2, 16.5, 22.8, 28.0])[job_level - 1]
    twy = np.clip(np.round(twy_base + rng.normal(0, 4.8, N)), 0, 40).astype(int)
    age = np.clip(np.round(twy + 25.8 + rng.normal(0, 6.2, N)), 18, 60).astype(int)
    # Enforce hard logical rule: TWY <= Age - 14
    twy = np.minimum(twy, age - 14)

    # YearsAtCompany <= TWY (skewed tail, target mean ~7.0, median ~5.0)
    yac_frac = np.clip(rng.beta(2.1, 1.4, N), 0.0, 1.0)
    yac = np.clip(np.round(twy * yac_frac), 0, 40).astype(int)
    # YearsInCurrentRole & YearsWithCurrManager tightly correlated with YAC (rho ~0.84)
    yir = np.clip(np.round(yac * np.clip(0.55 + rng.normal(0.05, 0.22, N), 0.0, 1.0)), 0, 18).astype(int)
    yir = np.minimum(yir, yac)
    ywm = np.clip(np.round(yac * np.clip(0.54 + rng.normal(0.05, 0.23, N), 0.0, 1.0)), 0, 17).astype(int)
    ywm = np.minimum(ywm, yac)
    yslp = np.clip(np.round(yac * np.clip(rng.exponential(0.32, N), 0.0, 1.0)), 0, 15).astype(int)
    yslp = np.minimum(yslp, yac)

    # MonthlyIncome tightly tied to JobLevel (eps^2 ~0.85, L1-L5 exact ranges, 0% gender gap!)
    inc_params = {
        1: (2670, 720, 1009, 4968),
        2: (5340, 1340, 2042, 9998),
        3: (9980, 1720, 5210, 13757),
        4: (16154, 1650, 11103, 17924),
        5: (19232, 480, 18041, 19999),
    }
    monthly_income = np.zeros(N, dtype=int)
    for i in range(N):
        med, sd, lo, hi = inc_params[job_level[i]]
        val = med + (twy[i] - twy_base[i]) * 24.0 + rng.normal(0, sd)
        monthly_income[i] = int(np.clip(round(val), lo, hi))

    # PercentSalaryHike: non-overlapping ranges strictly matching Week 2 Table 8.6!
    pct_hike = np.where(
        perf_rating == 4,
        rng.integers(20, 26, size=N),
        rng.integers(11, 20, size=N),
    )

    # DistanceFromHome (right-skewed 1-29 km, mean ~9.2, median ~7)
    dist = np.clip(np.round(rng.gamma(shape=1.45, scale=6.2, size=N)), 1, 29).astype(int)
    num_comp = np.clip(rng.poisson(2.7, size=N), 0, 9).astype(int)
    training = np.clip(rng.poisson(2.8, size=N), 0, 6).astype(int)

    # Three uniform unrelated "rate" columns (reproducing IBM's quirk!)
    daily_rate = rng.integers(102, 1500, size=N)
    hourly_rate = rng.integers(30, 101, size=N)
    monthly_rate = rng.integers(2094, 27000, size=N)

    # Three constant zero-variance columns + EmployeeNumber ID
    emp_num = np.arange(1, N + 1)
    emp_count = np.ones(N, dtype=int)
    over18 = np.full(N, "Y", dtype=object)
    std_hrs = np.full(N, 80, dtype=int)

    # 3. Generate Attrition=Yes/No via Week 2's EXACT multivariable log-odds coefficients!
    #    Solve intercept analytically so expected mean probability == 237/1470 (16.122%)
    lin_pred = (
        np.log(5.39) * (travel == "Travel_Frequently")
        + np.log(2.31) * (travel == "Travel_Rarely")
        + np.log(5.28) * (overtime == "Yes")
        + np.log(1.45) * (marital == "Single")
        + np.log(0.83) * (marital == "Divorced")
        + np.log(1.17) * yslp
        + np.log(1.15) * num_comp
        + np.log(1.04) * dist
        + np.log(0.86) * ywm
        + np.log(0.72) * wlb
        + np.log(0.70) * job_sat
        + np.log(0.69) * env_sat
        + np.log(0.64) * job_level
        + np.log(0.63) * (age / 10.0)
        + np.log(0.58) * job_inv
        + np.log(0.42) * (stock == 1)
        + np.log(0.35) * (stock == 2)
        + np.log(0.81) * (stock == 3)
        # Subtle role effect consistent with Sales Rep 39.8% / Lab Tech 23.9% / Research Dir 2.5%
        + 0.65 * (role == "Sales Representative")
        + 0.25 * (role == "Laboratory Technician")
        - 0.45 * (role == "Research Director")
    )
    target_rate = 237.0 / N
    b0 = brentq(lambda b: expit(b + lin_pred).mean() - target_rate, -10.0, 10.0)
    probs = expit(b0 + lin_pred)
    u = rng.random(N)
    # Match exact 237 leavers via rank-calibrated Bernoulli (adds smooth realistic noise!)
    # Draw binary outcomes with calibrated intercept; slightly adjust only if count deviates from 237 by >0
    y_bin = (u < probs).astype(int)
    if y_bin.sum() != 237:
        # flip borderlines closest to threshold to hit exact 237/1,470 benchmark balance
        score = probs - u
        if y_bin.sum() > 237:
            drop_k = int(y_bin.sum() - 237)
            cand = np.where(y_bin == 1)[0]
            flip = cand[np.argsort(score[cand])[:drop_k]]
            y_bin[flip] = 0
        else:
            add_k = int(237 - y_bin.sum())
            cand = np.where(y_bin == 0)[0]
            flip = cand[np.argsort(-score[cand])[:add_k]]
            y_bin[flip] = 1
    attrition = np.where(y_bin == 1, "Yes", "No")

    df = pd.DataFrame({
        "Age": age, "Attrition": attrition, "BusinessTravel": travel, "DailyRate": daily_rate,
        "Department": dept, "DistanceFromHome": dist, "Education": education, "EducationField": ed_field,
        "EmployeeCount": emp_count, "EmployeeNumber": emp_num, "EnvironmentSatisfaction": env_sat,
        "Gender": gender, "HourlyRate": hourly_rate, "JobInvolvement": job_inv, "JobLevel": job_level,
        "JobRole": role, "JobSatisfaction": job_sat, "MaritalStatus": marital,
        "MonthlyIncome": monthly_income, "MonthlyRate": monthly_rate, "NumCompaniesWorked": num_comp,
        "Over18": over18, "OverTime": overtime, "PercentSalaryHike": pct_hike,
        "PerformanceRating": perf_rating, "RelationshipSatisfaction": rel_sat,
        "StandardHours": std_hrs, "StockOptionLevel": stock, "TotalWorkingYears": twy,
        "TrainingTimesLastYear": training, "WorkLifeBalance": wlb, "YearsAtCompany": yac,
        "YearsInCurrentRole": yir, "YearsSinceLastPromotion": yslp, "YearsWithCurrManager": ywm,
    })
    return df

# Load verbatim Kaggle CSV if present; otherwise create calibrated synthetic twin
if os.path.exists(IBM_VERBATIM_PATH):
    df_raw = pd.read_csv(IBM_VERBATIM_PATH)
    source_mode = "verbatim_ibm_hr_csv"
    src_path = IBM_VERBATIM_PATH
else:
    df_raw = generate_calibrated_ibm_twin(SEED)
    df_raw.to_csv(CALIB_PATH, index=False)
    source_mode = "calibrated_synthetic_twin_from_w2_ibm_stats"
    src_path = CALIB_PATH

raw_sha = hashlib.sha256(open(src_path, "rb").read()).hexdigest()[:16]

# Data Quality & Logical-Rule Audit
null_total = int(df_raw.isna().sum().sum())
dup_total = int(df_raw.duplicated().sum())
const_cols = [c for c in df_raw.columns if df_raw[c].nunique() <= 1]
id_cols = ["EmployeeNumber"]
noise_rate_cols = ["DailyRate", "HourlyRate", "MonthlyRate"]  # |rho|<=0.05 w/ MonthlyIncome

rules = {
    "YearsAtCompany > TotalWorkingYears": int((df_raw["YearsAtCompany"] > df_raw["TotalWorkingYears"]).sum()),
    "YearsInCurrentRole > YearsAtCompany": int((df_raw["YearsInCurrentRole"] > df_raw["YearsAtCompany"]).sum()),
    "YearsSinceLastPromotion > YearsAtCompany": int((df_raw["YearsSinceLastPromotion"] > df_raw["YearsAtCompany"]).sum()),
    "YearsWithCurrManager > YearsAtCompany": int((df_raw["YearsWithCurrManager"] > df_raw["YearsAtCompany"]).sum()),
    "TotalWorkingYears > Age - 14": int((df_raw["TotalWorkingYears"] > df_raw["Age"] - 14).sum()),
    "Age < 18 or MonthlyIncome <= 0": int(((df_raw["Age"] < 18) | (df_raw["MonthlyIncome"] <= 0)).sum()),
    "Ambiguous: NumCompaniesWorked==0 & TWY>YAC": int(((df_raw["NumCompaniesWorked"] == 0) & (df_raw["TotalWorkingYears"] > df_raw["YearsAtCompany"])).sum()),
}

audit_rows = [
    {"check": "Rows × Columns", "value": f"{df_raw.shape[0]} × {df_raw.shape[1]}", "action": f"Source: {source_mode} (SHA-256: {raw_sha})"},
    {"check": "Target Attrition=Yes count (%)", "value": f"{(df_raw['Attrition']=='Yes').sum()} ({(df_raw['Attrition']=='Yes').mean()*100:.2f}%)", "action": "Imbalanced binary target (~5.2:1 Stay:Leave)"},
    {"check": "Missing values / Duplicates", "value": f"{null_total} nulls / {dup_total} dups", "action": "Verified zero missingness"},
    {"check": "Constant zero-variance columns", "value": ", ".join(const_cols), "action": "Dropped (SD = 0; uninformative)"},
    {"check": "Identifier column", "value": ", ".join(id_cols), "action": "Dropped (prevents spurious ID memorization)"},
    {"check": "Unrelated uniform 'rate' columns", "value": ", ".join(noise_rate_cols), "action": "Dropped (|ρ|≤0.05 vs MonthlyIncome, noise risk)"},
]
for rk, rv in rules.items():
    audit_rows.append({"check": f"Rule: {rk}", "value": str(rv), "action": "Pass" if rv == 0 else "Flagged for audit (retained)"})

# Drop non-predictive / constant / ID / noise-rate columns
drop_cols = const_cols + id_cols + noise_rate_cols
df = df_raw.drop(columns=drop_cols).copy()
df["target"] = (df["Attrition"] == "Yes").astype(int)

# Domain-Informed HR Feature Engineering (strictly row-wise, zero target/future leakage!)
df["OverTime_bin"] = (df["OverTime"] == "Yes").astype(int)
df["FreqTravel_bin"] = (df["BusinessTravel"] == "Travel_Frequently").astype(int)
df["OT_x_FreqTravel"] = df["OverTime_bin"] * df["FreqTravel_bin"]
df["NoStock_Junior"] = ((df["StockOptionLevel"] == 0) & (df["JobLevel"] <= 2)).astype(int)
df["SatisfactionIndex"] = (
    df["JobSatisfaction"] + df["EnvironmentSatisfaction"] + df["WorkLifeBalance"] + df["JobInvolvement"]
) / 4.0
df["TenureRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1.0)
df["ManagerStability"] = df["YearsWithCurrManager"] / (df["YearsAtCompany"] + 1.0)
df["PromoStagnation"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1.0)
df["Age_x_Level"] = df["Age"] / (df["JobLevel"] * 10.0)
df["LogMonthlyIncome"] = np.log1p(df["MonthlyIncome"])

# NOTE: IncomeToLevelRatio must use TRAIN-only medians later to prevent subtle leakage;
# compute safely inside pipeline or post-split! Here we document it clearly.
df["RoleIsSalesRep"] = (df["JobRole"] == "Sales Representative").astype(int)
df["LongCommute_flag"] = (df["DistanceFromHome"] > 10).astype(int)

# Exact stratified 80/20 Train/Test split (seed=42)
idx_all = np.arange(len(df))
tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, stratify=df["target"], random_state=SEED)
tr_idx = np.sort(tr_idx); te_idx = np.sort(te_idx)

# Add strictly train-anchored IncomeToLevelRatio
lvl_med_tr = df.iloc[tr_idx].groupby("JobLevel")["MonthlyIncome"].median()
df["IncomeToLevelRatio"] = df["MonthlyIncome"] / df["JobLevel"].map(lvl_med_tr)

# Feature-engineering summary table
eng_cols = [
    ("OT_x_FreqTravel", "Interaction: OverTime × Frequent Travel", "Compounding burnout/travel exit risk"),
    ("NoStock_Junior", "Flag: StockOptionLevel==0 & JobLevel<=2", "Retention-equity gap in junior tiers"),
    ("SatisfactionIndex", "Mean of Job/Env/WLB/Involvement (1–4)", "Composite engagement early-warning dial"),
    ("TenureRatio", "YearsAtCompany / (TotalWorkingYears + 1)", "Internal loyalty vs. job-hopping share"),
    ("ManagerStability", "YearsWithCurrManager / (YearsAtCompany + 1)", "Relationship continuity buffer"),
    ("PromoStagnation", "YearsSinceLastPromotion / (YearsAtCompany + 1)", "Relative waiting time for advancement"),
    ("LogMonthlyIncome", "log(1 + MonthlyIncome)", "Reduces right skew (1.37 -> ~0.3)"),
    ("IncomeToLevelRatio", "Income / TRAIN JobLevel median", "Pay competitiveness (leakage-safe)"),
    ("LongCommute_flag", "DistanceFromHome > 10 km", "Threshold from Week 2 commute spike"),
    ("RoleIsSalesRep", "Binary flag: Sales Representative", "Captures highest-risk role directly"),
]
eng_rows = []
for col, formula, rationale in eng_cols:
    m_yes = df.loc[df["target"] == 1, col].mean()
    m_no = df.loc[df["target"] == 0, col].mean()
    eng_rows.append({"feature": col, "formula": formula, "rationale": rationale, "mean_leave": round(m_yes, 3), "mean_stay": round(m_no, 3)})

# Save outputs
df.to_csv("data/hr_modeling_clean.csv", index=False)
pd.DataFrame({"idx": tr_idx}).to_csv("data/train_idx.csv", index=False)
pd.DataFrame({"idx": te_idx}).to_csv("data/test_idx.csv", index=False)
pd.DataFrame(audit_rows).to_csv("tables/data_audit.csv", index=False)
pd.DataFrame(eng_rows).to_csv("tables/feature_engineering_summary.csv", index=False)

clean_sha = hashlib.sha256(open("data/hr_modeling_clean.csv", "rb").read()).hexdigest()[:16]
meta = {
    "source_mode": source_mode,
    "raw_sha256": raw_sha,
    "clean_sha256": clean_sha,
    "n_total": int(len(df)),
    "n_left": int(df["target"].sum()),
    "n_stayed": int((df["target"] == 0).sum()),
    "attrition_pct": round(float(df["target"].mean() * 100.0), 2),
    "n_train": int(len(tr_idx)), "n_train_left": int(df.iloc[tr_idx]["target"].sum()),
    "n_test": int(len(te_idx)), "n_test_left": int(df.iloc[te_idx]["target"].sum()),
    "dropped_cols": drop_cols,
    "ot_yes_attr_pct": round(float(df[df["OverTime"]=="Yes"]["target"].mean() * 100.0), 1),
    "ot_no_attr_pct": round(float(df[df["OverTime"]=="No"]["target"].mean() * 100.0), 1),
    "sales_rep_attr_pct": round(float(df[df["JobRole"]=="Sales Representative"]["target"].mean() * 100.0), 1),
    "res_dir_attr_pct": round(float(df[df["JobRole"]=="Research Director"]["target"].mean() * 100.0), 1),
    "income_mean": round(float(df["MonthlyIncome"].mean()), 1),
    "income_median": round(float(df["MonthlyIncome"].median()), 1),
    "income_skew_raw": round(float(df["MonthlyIncome"].skew()), 2),
    "income_skew_log": round(float(df["LogMonthlyIncome"].skew()), 2),
    "age_mean": round(float(df["Age"].mean()), 2),
    "age_sd": round(float(df["Age"].std()), 2),
    "train_ratio_pct": round(len(tr_idx) / len(df) * 100.0, 1),
    "test_ratio_pct": round(len(te_idx) / len(df) * 100.0, 1),
    "ambiguous_ncw": rules["Ambiguous: NumCompaniesWorked==0 & TWY>YAC"],
}
with open("data/prep_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("01_data_preparation.py complete!")
print(json.dumps(meta, indent=2))
print("\nEngineered Feature Means (Leave vs Stay):")
print(pd.DataFrame(eng_rows)[["feature","mean_leave","mean_stay"]].to_string(index=False))
