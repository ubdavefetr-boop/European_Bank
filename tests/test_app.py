import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app import build_customer_row, classify_risk


def test_classify_risk_thresholds():
    assert classify_risk(0.75) == "High"
    assert classify_risk(0.5) == "Medium"
    assert classify_risk(0.2) == "Low"


def test_build_customer_row_calculates_balance_ratio():
    row = build_customer_row(
        {
            "CreditScore": 600,
            "Geography": "France",
            "Gender": "Female",
            "Age": 35,
            "Tenure": 3,
            "Balance": 120000,
            "NumOfProducts": 2,
            "HasCrCard": 1,
            "IsActiveMember": 1,
            "EstimatedSalary": 100000,
        }
    )
    assert row["BalanceToSalaryRatio"] == 1.2
