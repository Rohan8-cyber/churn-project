"""Step 3: cleaning + feature engineering (shared by notebooks, training and the app)."""
import pandas as pd

from .config import RAW_CSV

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges",
                    "num_addons", "num_services", "avg_spend_per_service"]

# gender is deliberately excluded from the model (fairness: it is not an actionable driver
# and adds no signal). SeniorCitizen is kept as a segment flag.
CATEGORICAL_FEATURES = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
                        "InternetService", *ADDON_COLS, "Contract", "PaperlessBilling",
                        "PaymentMethod", "tenure_group"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn"


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df["Churn"] == "Yes").astype(int)
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 11, 23, 47, 72],
                                labels=["0-11 mo", "12-23 mo", "24-47 mo", "48+ mo"]).astype(str)
    df["num_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    df["num_services"] = ((df["PhoneService"] == "Yes").astype(int)
                          + (df["MultipleLines"] == "Yes").astype(int)
                          + (df["InternetService"] != "No").astype(int)
                          + df["num_addons"])
    df["avg_spend_per_service"] = df["MonthlyCharges"] / df["num_services"].clip(lower=1)
    return df


def load_features() -> pd.DataFrame:
    return engineer(load_raw())
