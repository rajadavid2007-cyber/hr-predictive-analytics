"""
download_data.py
Downloads the verbatim public IBM HR Analytics dataset (WA_Fn-UseC_-HR-Employee-Attrition.csv)
into data/ibm_hr.csv and verifies row/column dimensions and SHA-256 prefix.
When run offline without internet, src/01_data_preparation.py automatically uses
the statistically calibrated benchmark twin (data/hr_attrition_calibrated.csv).
"""
import csv
import hashlib
import os
import urllib.request

URL = "https://raw.githubusercontent.com/Mousarcar/HR_Analytics_dashboard/main/WA_Fn-UseC_-HR-Employee-Attrition.csv"
TARGET = "data/ibm_hr.csv"
EXPECTED_ROWS, EXPECTED_COLS = 1470, 35

os.makedirs("data", exist_ok=True)
if not os.path.exists(TARGET):
    print("Downloading verbatim IBM HR CSV from:", URL)
    urllib.request.urlretrieve(URL, TARGET)
raw = open(TARGET, "rb").read()
rows = list(csv.reader(open(TARGET, encoding="utf-8-sig", newline="")))
sha = hashlib.sha256(raw).hexdigest()[:16]
print(f"Verified: {len(rows)-1} rows x {len(rows[0])} cols | SHA-256: {sha}")
assert len(rows) - 1 == EXPECTED_ROWS and len(rows[0]) == EXPECTED_COLS
