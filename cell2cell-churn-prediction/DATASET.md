# Dataset — Cell2Cell Telecom Churn

## Overview

The **Cell2Cell dataset** is a classic telecom customer churn dataset containing behavioral and demographic data for customers from a US wireless company.

---

## Data Source

- **Format:** CSV (comma-separated values)
- **Training set:** `cell2celltrain.csv` (~39,000 samples)
- **Holdout set:** `cell2cellholdout.csv` (~39,000 samples)
- **Target variable:** `Churn` (binary: "Yes" / "No")
- **Features:** 70+ raw features (reduced to 50+ after preprocessing)

---

## Dataset Statistics

| Property | Value |
|---|---|
| Total training samples | ~39,000 |
| Total holdout samples | ~39,000 |
| Features (raw) | 70+ |
| Features (processed) | 60+ |
| Churn rate | ~27% |
| Class imbalance ratio | 1:2.7 (No:Yes) |

---

## Churn Distribution

```
No Churn  (0): ~73%
Churn     (1): ~27%
```

This moderate imbalance justifies the use of **SMOTETomek** resampling in the modeling pipeline.

---

## Feature Categories

### Demographics
- `AgeHH1`, `AgeHH2` — Age of household members
- `IncomeGroup` — Household income bracket
- `CreditRating` — Credit rating category
- `Customer Value` — Lifetime value score

### Account & Service
- `Tenure` — Months as customer
- `TotalRecurringCharge` — Monthly recurring charges
- `MonthlyRevenue` — Monthly revenue from customer
- `MonthlyMinutes` — Monthly usage in minutes

### Usage Patterns
- `OverageMinutes` — Minutes exceeding plan
- `RoamingCalls` — Roaming call count
- `PercChangeMinutes` — % change in usage (month-over-month)
- `PercChangeRevenues` — % change in revenue (month-over-month)

### Equipment
- `CurrentEquipmentDays` — Days since equipment purchased
- `HandsetPrice` — Cost of current handset

### Behavioral
- `AdjustmentFlag` — Adjustment/complaint history
- `DropVoiceCalls` — Dropped call count
- `RejectedCalls` — Rejected call count
- `CustServCalls` — Customer service calls

---

## Data Quality Issues (Pre-Processing)

| Issue | Treatment |
|---|---|
| Duplicates (on CustomerID) | Keep first occurrence |
| "Unknown" in HandsetPrice | Treat as missing → KNN imputation |
| 0 values in AgeHH1/AgeHH2 | Treat as missing → KNN imputation |
| CreditRating format (e.g., "1-Highest") | Extract numeric part |
| Missing numerics | KNN imputation (k=5) |
| Missing categoricals | Mode imputation |
| Low non-zero ratio (<0.5%) | Drop column |
| Skewed numerics (skew>2) | Cap at 99th percentile |

---

## Class Imbalance

The dataset exhibits a **moderate class imbalance**:

```
Class 0 (No Churn):  73%
Class 1 (Churn):     27%
Ratio (0:1):         2.7:1
```

**Impact on modeling:**
- Accuracy alone is misleading (73% baseline by always predicting "No Churn")
- ROC-AUC and precision-recall curves are more informative
- **SMOTETomek resampling** is applied to balance the training set before XGBoost

---

## Missing Values Summary

Common missing columns (after cleaning):
- `AgeHH1`, `AgeHH2` (~15-20% missing)
- `HandsetPrice` (~5% missing as "Unknown")
- Others: < 5%

**Strategy:** KNN imputation for numerics preserves correlations better than mean/median.

---

## Feature Engineering Output

After preprocessing and feature engineering, the dataset grows from 70 raw features to **60-70 processed features** including:

- 11 new binary/derived features (flags, ratios)
- 4 log-transformed features
- 1 interaction term

See `PREPROCESSING.md` for full details.

---

## Train/Test/Holdout Split

| Set | Samples | Purpose |
|---|---|---|
| **Train** | ~31,200 (80%) | Model training & validation |
| **Test** | ~7,800 (20%) | Final evaluation (stratified by churn) |
| **Holdout** | ~39,000 | Independent evaluation / deployment prediction |

**Stratified split:** ensures churn ratio is preserved in both train and test sets (~27% in each).
