"""
predict_employee.py — Standalone CLI scoring utility for models/best_attrition_pipeline.joblib
Author: Rajapandi D

Usage:
    python models/predict_employee.py --input data/hr_modeling_clean.csv --output predictions.csv --threshold 0.20

ETHICAL GUARDRAIL: Risk probabilities and tiers are strictly for supportive stay interviews
and workload reviews — NEVER for hiring, pay cuts, promotion blocks, or termination decisions.
"""
import argparse
import joblib
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="CSV with required HR feature columns")
    p.add_argument("--output", default="attrition_predictions.csv")
    p.add_argument("--threshold", type=float, default=0.20, help="HR cost-optimal probability cutoff")
    args = p.parse_args()

    pipe = joblib.load("models/best_attrition_pipeline.joblib")
    df = pd.read_csv(args.input)
    probs = pipe.predict_proba(df)[:, 1]
    out = pd.DataFrame({
        "attrition_prob": probs.round(4),
        "flag_stay_interview": (probs >= args.threshold).astype(int),
        "risk_tier": pd.cut(probs, [-0.01, 0.15, 0.30, 1.01], labels=["Low", "Medium", "High"]),
    })
    out.to_csv(args.output, index=False)
    print(f"Scored {len(out)} employees -> {args.output} (flagged: {int(out['flag_stay_interview'].sum())})")
    print("NOTE: Use risk tiers strictly for supportive stay interviews — never punitive HR actions.")

if __name__ == "__main__":
    main()
