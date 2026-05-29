# -*- coding: utf-8 -*-
"""
01_preprocessing.py
────────────────────────────────────────────────────────────────
Cell2Cell Churn Dataset — Preprocessing & Feature Engineering
────────────────────────────────────────────────────────────────
Steps:
  1.  Load train & holdout CSVs
  2.  Data cleaning (duplicates, nulls, type fixes)
  3.  Column pruning (ID, near-zero columns)
  4.  KNN imputation for numerics, mode imputation for categoricals
  5.  Rare category grouping
  6.  Feature engineering (flags, ratios, log transforms, interactions)
  7.  Outlier capping (99th percentile for skewed features)
  8.  One-hot encoding
  9.  Train/test split (80/20 stratified)
  10. StandardScaler (fit on train, transform test & holdout)
  11. Save processed CSVs for downstream model scripts

Outputs (saved to current directory):
  X_train_processed.csv
  X_test_processed.csv
  y_train.csv
  y_test.csv
  X_holdout_processed.csv
  y_holdout.csv  (only if holdout labels are present)

Usage:
  python 01_preprocessing.py
  (requires cell2celltrain.csv and cell2cellholdout.csv in the same directory)
────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ─── 1. Load Data ────────────────────────────────────────────────
print("------ Train Data Preprocessing ------")
df = pd.read_csv("cell2celltrain.csv")
df.columns = df.columns.str.strip()

print("Raw Train Dataset Shape:", df.shape)
print("Unique Customer IDs:", df["CustomerID"].nunique())

# ─── 2. Data Cleaning ────────────────────────────────────────────
df = df.drop_duplicates(subset="CustomerID", keep="first")

df["HandsetPrice"] = df["HandsetPrice"].replace("Unknown", np.nan)

age_cols = ["AgeHH1", "AgeHH2"]
for col in age_cols:
    if col in df.columns:
        df[col] = df[col].replace(0, np.nan)

# Extract numeric from CreditRating (e.g., "1-Highest" → 1)
df["CreditRating"] = df["CreditRating"].str.extract(r"(\d)").astype(float)

# Drop rows with >30% missing values
df = df.dropna(thresh=int(0.7 * df.shape[1]))
print("Train Shape after row filtering:", df.shape)

print("\nChurn Distribution (%):")
print(df["Churn"].value_counts(normalize=True) * 100)

# ─── 3. Column Dropping ──────────────────────────────────────────
df.drop("CustomerID", axis=1, inplace=True)

num_cols = df.select_dtypes(include=["int64", "float64"]).columns
low_nonzero = [col for col in num_cols if (df[col] != 0).mean() < 0.005]
df.drop(columns=low_nonzero, inplace=True)
print("\nLow non-zero columns dropped:", low_nonzero)

# ─── 4. Identify Column Types ────────────────────────────────────
num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = df.select_dtypes(include=["object"]).columns.drop("Churn").tolist()
print("\nNumerical Columns:", len(num_cols))
print("Categorical Columns:", len(cat_cols))

# ─── 5. Handle Missing Values ────────────────────────────────────
print("\nTotal nulls before imputation:", df.isnull().sum().sum())

knn_imputer = KNNImputer(n_neighbors=5)
df[num_cols] = pd.DataFrame(
    knn_imputer.fit_transform(df[num_cols]), columns=num_cols, index=df.index
)

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Total nulls after imputation:", df.isnull().sum().sum())

num_impute_model = knn_imputer
cat_impute_values = {col: df[col].mode()[0] for col in cat_cols}

# ─── 6. Group Rare Categories ────────────────────────────────────
rare_threshold = 0.01
for col in cat_cols:
    if df[col].nunique() > 10:
        counts = df[col].value_counts(normalize=True)
        df[col] = df[col].apply(lambda x: x if counts.get(x, 0) >= rare_threshold else "Other")

# ─── 7. Feature Engineering ──────────────────────────────────────
print("\n--- Adding Engineered Features ---")

df["OverageFlag"]          = (df["OverageMinutes"] > 0).astype(int)
df["HighOverage"]          = (df["OverageMinutes"] > df["OverageMinutes"].quantile(0.90)).astype(int)
df["RevenuePerMinute"]     = df["MonthlyRevenue"] / (df["MonthlyMinutes"] + 1e-3)
df["RevenuePerRecurring"]  = df["MonthlyRevenue"] / (df["TotalRecurringCharge"] + 1e-3)

df["UsageDecline"]   = (df["PercChangeMinutes"] < 0).astype(int)
df["RevenueDecline"] = (df["PercChangeRevenues"] < 0).astype(int)
df["DeclineBoth"]    = df["UsageDecline"] & df["RevenueDecline"]

df["EquipmentAgeMonths"] = df["CurrentEquipmentDays"] // 30
df["OldEquipment"]       = (df["CurrentEquipmentDays"] > 365).astype(int)

df["HighRoaming"] = (df["RoamingCalls"] > 10).astype(int)

skewed_cols = ["MonthlyRevenue", "MonthlyMinutes", "OverageMinutes", "RoamingCalls"]
for col in skewed_cols:
    if col in df.columns:
        df[f"{col}_Log"] = np.log1p(df[col])

df["Overage_x_Decline"] = df["OverageFlag"] * df["UsageDecline"]

new_num_cols = (
    ["OverageFlag", "HighOverage", "RevenuePerMinute", "RevenuePerRecurring",
     "UsageDecline", "RevenueDecline", "DeclineBoth", "EquipmentAgeMonths",
     "OldEquipment", "HighRoaming", "Overage_x_Decline"]
    + [f"{col}_Log" for col in skewed_cols]
)
num_cols += new_num_cols

# ─── 8. Outlier Capping (99th percentile for skewed features) ────
for col in num_cols:
    if df[col].skew() > 2:
        cap = df[col].quantile(0.99)
        df[col] = np.clip(df[col], None, cap)

# ─── 9. Encoding ─────────────────────────────────────────────────
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

print("\nShape Before Encoding:", X.shape)
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print("Shape After Encoding:", X.shape)

# ─── 10. Train-Test Split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain Shape:", X_train.shape, "| Test Shape:", X_test.shape)

# ─── 11. Scaling ─────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_df  = pd.DataFrame(X_test_scaled,  columns=X.columns)

X_train_df.to_csv("X_train_processed.csv", index=False)
X_test_df.to_csv("X_test_processed.csv",   index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv",   index=False)

print("\nTrain/test CSVs saved.")

# ─── 12. Holdout Preprocessing ───────────────────────────────────
print("\n------ Holdout Data Preprocessing ------")
holdout_df = pd.read_csv("cell2cellholdout.csv")
holdout_df.columns = holdout_df.columns.str.strip()

print("Raw Holdout Shape:", holdout_df.shape)

holdout_df = holdout_df.drop_duplicates(subset="CustomerID", keep="first")
holdout_df["HandsetPrice"] = holdout_df["HandsetPrice"].replace("Unknown", np.nan)
for col in age_cols:
    if col in holdout_df.columns:
        holdout_df[col] = holdout_df[col].replace(0, np.nan)
holdout_df["CreditRating"] = holdout_df["CreditRating"].str.extract(r"(\d)").astype(float)

holdout_df.drop("CustomerID", axis=1, inplace=True)
holdout_df.drop(columns=low_nonzero, inplace=True, errors="ignore")

if "Churn" in holdout_df.columns and holdout_df["Churn"].notna().sum() > 0:
    X_holdout = holdout_df.drop("Churn", axis=1)
    y_holdout = holdout_df["Churn"].map({"No": 0, "Yes": 1})
else:
    X_holdout = holdout_df.copy()
    y_holdout = None

num_hold_cols = [c for c in num_cols if c in X_holdout.columns]
X_holdout[num_hold_cols] = num_impute_model.transform(X_holdout[num_hold_cols])

for col, val in cat_impute_values.items():
    if col in X_holdout.columns:
        X_holdout[col] = X_holdout[col].fillna(val)

for col in cat_cols:
    if col in X_holdout.columns and X_holdout[col].nunique() > 10:
        counts = X_holdout[col].value_counts(normalize=True)
        X_holdout[col] = X_holdout[col].apply(
            lambda x: x if counts.get(x, 0) >= rare_threshold else "Other"
        )

# Apply same engineered features
X_holdout["OverageFlag"]         = (X_holdout["OverageMinutes"] > 0).astype(int)
X_holdout["HighOverage"]         = (X_holdout["OverageMinutes"] > X_holdout["OverageMinutes"].quantile(0.90)).astype(int)
X_holdout["RevenuePerMinute"]    = X_holdout["MonthlyRevenue"] / (X_holdout["MonthlyMinutes"] + 1e-3)
X_holdout["RevenuePerRecurring"] = X_holdout["MonthlyRevenue"] / (X_holdout["TotalRecurringCharge"] + 1e-3)
X_holdout["UsageDecline"]        = (X_holdout["PercChangeMinutes"] < 0).astype(int)
X_holdout["RevenueDecline"]      = (X_holdout["PercChangeRevenues"] < 0).astype(int)
X_holdout["DeclineBoth"]         = X_holdout["UsageDecline"] & X_holdout["RevenueDecline"]
X_holdout["EquipmentAgeMonths"]  = X_holdout["CurrentEquipmentDays"] // 30
X_holdout["OldEquipment"]        = (X_holdout["CurrentEquipmentDays"] > 365).astype(int)
X_holdout["HighRoaming"]         = (X_holdout["RoamingCalls"] > 10).astype(int)
for col in skewed_cols:
    if col in X_holdout.columns:
        X_holdout[f"{col}_Log"] = np.log1p(X_holdout[col])
X_holdout["Overage_x_Decline"] = X_holdout["OverageFlag"] * X_holdout["UsageDecline"]

for col in num_cols:
    if col in X_holdout.columns and X_holdout[col].skew() > 2:
        cap = X_holdout[col].quantile(0.99)
        X_holdout[col] = np.clip(X_holdout[col], None, cap)

X_holdout = pd.get_dummies(X_holdout, columns=cat_cols, drop_first=True)
X_holdout = X_holdout.reindex(columns=X.columns, fill_value=0)
X_holdout_scaled = scaler.transform(X_holdout)

X_holdout_df = pd.DataFrame(X_holdout_scaled, columns=X.columns)
X_holdout_df.to_csv("X_holdout_processed.csv", index=False)
if y_holdout is not None:
    y_holdout.to_csv("y_holdout.csv", index=False)

print("\nFinal Holdout Shape:", X_holdout_df.shape)

# ─── Final Checks ────────────────────────────────────────────────
print("\n------ Final Checks ------")
print("Train shape:  ", X_train_df.shape)
print("Test shape:   ", X_test_df.shape)
print("Holdout shape:", X_holdout_df.shape)
print("Columns match:", list(X_train_df.columns) == list(X_holdout_df.columns))
print("\nPreprocessing complete. All CSVs saved.")
