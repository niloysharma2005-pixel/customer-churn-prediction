# Preprocessing & Feature Engineering

## Overview

The preprocessing pipeline (`01_preprocessing.py`) transforms raw Cell2Cell data into a clean, engineered feature matrix ready for modeling. The pipeline is designed to:

1. Clean raw data (duplicates, type fixes, missing values)
2. Engineer informative features from raw columns
3. Handle outliers without losing signal
4. Prepare data for train/test split and scaling

---

## Step-by-Step Process

### 1. Data Loading & Initial Cleaning

```python
df = pd.read_csv("cell2celltrain.csv")
```

**Actions:**
- Strip whitespace from column names
- Remove exact duplicates (keep first by CustomerID)
- Replace "Unknown" in `HandsetPrice` with NaN
- Replace 0 in age columns with NaN (known data quality issue)
- Extract numeric from `CreditRating` (e.g., "1-Highest" → 1.0)
- Drop rows with >30% missing values

**Result:** Clean dataset, ~39K → ~38.5K samples

---

### 2. Column Dropping (Soft Approach)

**Only drop:**
- `CustomerID` (ID, not a feature)
- Columns with <0.5% non-zero values (near-zero variance)

**Keep:** All other columns, even if rare/sparse, as they may carry signal.

---

### 3. Missing Value Imputation

| Type | Imputation Method |
|---|---|
| Numeric | KNN (k=5) |
| Categorical | Mode |

**Why KNN for numerics?**
- Preserves correlations between features
- Better than mean/median for skewed distributions
- Suitable for medium-sized datasets

**KNN fit:** Computed on training set, applied to test and holdout.

---

### 4. Rare Category Grouping

For categorical columns with >10 unique values:

```python
threshold = 0.01  # 1%
for col in categorical_cols:
    if col.nunique() > 10:
        df[col] = df[col].apply(
            lambda x: x if (df[col] == x).mean() >= threshold else 'Other'
        )
```

**Benefit:** Reduces one-hot encoding explosion and improves model generalization.

---

### 5. Feature Engineering

#### 5.1 Overage & Usage Flags

```python
df['OverageFlag']    = (df['OverageMinutes'] > 0).astype(int)
df['HighOverage']    = (df['OverageMinutes'] > df['OverageMinutes'].quantile(0.90)).astype(int)
```

**Rationale:** Overage is a strong churn signal; binary flags are more interpretable than raw values.

#### 5.2 Efficiency Ratios

```python
df['RevenuePerMinute']    = df['MonthlyRevenue'] / (df['MonthlyMinutes'] + 1e-3)
df['RevenuePerRecurring'] = df['MonthlyRevenue'] / (df['TotalRecurringCharge'] + 1e-3)
```

**Rationale:** Capture customer profitability per unit usage; normalize against subscription tiers.

#### 5.3 Trend Flags

```python
df['UsageDecline']    = (df['PercChangeMinutes'] < 0).astype(int)
df['RevenueDecline']  = (df['PercChangeRevenues'] < 0).astype(int)
df['DeclineBoth']     = df['UsageDecline'] & df['RevenueDecline']
```

**Rationale:** Declining usage AND revenue is a strong churn risk indicator.

#### 5.4 Equipment Age

```python
df['EquipmentAgeMonths'] = df['CurrentEquipmentDays'] // 30
df['OldEquipment']       = (df['CurrentEquipmentDays'] > 365).astype(int)
```

**Rationale:** Older equipment may drive churn (desire for upgrade); binned version captures threshold effect.

#### 5.5 Roaming Behavior

```python
df['HighRoaming'] = (df['RoamingCalls'] > 10).astype(int)
```

**Rationale:** Heavy roaming = different usage pattern; may indicate churn risk or business/travel profile.

#### 5.6 Log Transforms (for skewed features)

```python
skewed_cols = ['MonthlyRevenue', 'MonthlyMinutes', 'OverageMinutes', 'RoamingCalls']
for col in skewed_cols:
    df[f'{col}_Log'] = np.log1p(df[col])  # log1p handles zeros
```

**Rationale:** Reduces skewness, compresses outliers, improves model fit.

#### 5.7 Interaction Terms

```python
df['Overage_x_Decline'] = df['OverageFlag'] * df['UsageDecline']
```

**Rationale:** Captures combined effect (overage + declining usage) on churn.

---

### 6. Outlier Handling

For highly skewed numeric features (skew > 2), cap at 99th percentile:

```python
for col in num_cols:
    if df[col].skew() > 2:
        cap = df[col].quantile(0.99)
        df[col] = np.clip(df[col], None, cap)
```

**Rationale:**
- Removes extreme outliers without deleting records
- Prevents outliers from dominating model (especially tree-based models)
- Preserves information for most customers

---

### 7. One-Hot Encoding

```python
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
```

**Result:** All categorical columns converted to binary indicators.

**Drop first:** Avoids multicollinearity (dummy variable trap).

---

### 8. Train/Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

- **Ratio:** 80/20
- **Stratified:** Churn ratio preserved in both sets (~27%)
- **Random seed:** 42 (reproducibility)

**Result:** ~31.2K train samples, ~7.8K test samples

---

### 9. Scaling

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)  # fit on train only!
```

**Why StandardScaler?**
- Zero mean, unit variance
- Essential for distance-based algorithms (KNN, SVM, neural networks)
- Tree-based models (RF, XGBoost) are scale-invariant, but scaling helps with regularization

**No data leakage:** Scaler fit on training set only, applied to test and holdout.

---

### 10. Holdout Preprocessing

Same pipeline applied to `cell2cellholdout.csv`:

1. Data cleaning (identical logic)
2. KNN imputation (using train-fitted KNN model)
3. Mode imputation (using train-fitted modes)
4. Feature engineering (identical formulas)
5. Outlier capping (using train-fitted quantiles)
6. One-hot encoding (aligned to train columns)
7. Scaling (using train-fitted scaler)

**Result:** Holdout set ready for deployment prediction.

---

## Feature Summary

| Type | Count | Examples |
|---|---|---|
| Original numeric | 30+ | MonthlyRevenue, Tenure, OverageMinutes |
| Original categorical | 10+ | State, ServiceArea, Contract |
| Engineered (flags) | 6 | OverageFlag, HighOverage, UsageDecline, etc. |
| Engineered (ratios) | 2 | RevenuePerMinute, RevenuePerRecurring |
| Engineered (log) | 4 | MonthlyRevenue_Log, etc. |
| Engineered (interaction) | 1 | Overage_x_Decline |
| **One-hot (from cat)** | ~25 | Various categorical indicators |
| **Total** | **~60-70** | Ready for modeling |

---

## Output Artifacts

After running `01_preprocessing.py`, the following CSV files are saved:

| File | Shape | Purpose |
|---|---|---|
| `X_train_processed.csv` | (31.2K, 60-70) | Scaled training features |
| `X_test_processed.csv` | (7.8K, 60-70) | Scaled test features |
| `y_train.csv` | (31.2K, 1) | Training labels (0/1) |
| `y_test.csv` | (7.8K, 1) | Test labels (0/1) |
| `X_holdout_processed.csv` | (39K, 60-70) | Scaled holdout features |
| `y_holdout.csv` | (39K, 1) | Holdout labels (0/1, if present) |

All features are standardized (mean=0, std=1).
