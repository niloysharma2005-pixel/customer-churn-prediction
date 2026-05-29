# Cell2Cell Churn Prediction

**Predictive ML Pipeline for Telecom Customer Churn Detection using XGBoost & Random Forest**

A comprehensive machine learning project for predicting customer churn in Cell2Cell telecom dataset. The pipeline includes advanced preprocessing, feature engineering, class imbalance handling (SMOTETomek), and model comparison (Random Forest vs. XGBoost).

---

## 📋 Project Overview

This project implements a production-ready churn prediction system with:

- **Dataset:** Cell2Cell telecom customer data (~39K training samples)
- **Target:** Binary classification (Churn: Yes/No)
- **Imbalance Ratio:** ~27% churn rate (imbalanced)
- **Best Model:** XGBoost + SMOTETomek resampling
- **Evaluation Protocol:** 80/20 stratified train/test split
- **Feature Engineering:** 15+ engineered features (flags, ratios, interactions, log transforms)
- **Outputs:** ROC-AUC, precision-recall curves, feature importance, predictions on holdout set

---

## 🗂️ File Structure

```
cell2cell-churn-prediction/
│
├── 01_preprocessing.py              ← Data cleaning, feature engineering, train/test split
├── 02_random_forest.py              ← Random Forest baseline model
├── 03_xgboost_smote.py              ← XGBoost + SMOTETomek (BEST MODEL)
│
├── README.md                         ← This file
├── DATASET.md                        ← Dataset description & statistics
├── PREPROCESSING.md                  ← Feature engineering & preprocessing details
├── MODELS.md                         ← Model architecture & training details
├── RESULTS.md                        ← Performance metrics & comparison
├── DEPLOYMENT.md                     ← Production deployment guide
│
├── requirements.txt                  ← Python dependencies
└── .gitignore                        ← Git ignore rules
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda

### Setup

```bash
git clone https://github.com/niloysharma2005-pixel/cell2cell-churn-prediction
cd cell2cell-churn-prediction
pip install -r requirements.txt
```

### Pipeline Execution

The project runs in **3 sequential steps**:

#### Step 1: Preprocessing

```bash
python 01_preprocessing.py
```

**Requires:** `cell2celltrain.csv` and `cell2cellholdout.csv` in the same directory

**Outputs:**
- `X_train_processed.csv` — Scaled training features
- `X_test_processed.csv` — Scaled test features
- `y_train.csv` — Training labels
- `y_test.csv` — Test labels
- `X_holdout_processed.csv` — Scaled holdout features
- `y_holdout.csv` — Holdout labels (if present)

#### Step 2: Random Forest Baseline

```bash
python 02_random_forest.py
```

**Outputs:**
- `rf_roc_curve.png` — ROC curve visualization
- Console metrics (Accuracy, Precision, Recall, F1, ROC-AUC)

#### Step 3: XGBoost + SMOTETomek (Best Model)

```bash
python 03_xgboost_smote.py
```

**Outputs:**
- `xgb_smote_confusion_matrix.png` — Confusion matrix heatmap
- `xgb_smote_roc_curve.png` — ROC curve (expected AUC ~0.74+)
- `xgb_smote_pr_curve.png` — Precision-recall curve
- `xgb_smote_feature_importance.png` — Top 15 features by gain
- Console metrics & classification report

---

## 📊 Data Pipeline

```
Raw CSV Files
     ↓
[01] Data Cleaning (duplicates, nulls, type fixes)
     ↓
[02] KNN Imputation (numerics) + Mode Imputation (categoricals)
     ↓
[03] Rare Category Grouping (for high-cardinality columns)
     ↓
[04] Feature Engineering (15+ engineered features)
     ↓
[05] Outlier Capping (99th percentile for skewed features)
     ↓
[06] One-Hot Encoding
     ↓
[07] Train/Test Split (80/20 stratified)
     ↓
[08] StandardScaler Normalization
     ↓
Processed CSVs (ready for modeling)
     ↓
[02] Random Forest (class_weight='balanced')
[03] XGBoost + SMOTETomek (hybrid resampling)
     ↓
Model Evaluation & Predictions
```

---

## 🎯 Model Performance

### XGBoost + SMOTETomek (Best Model)

| Metric | Value |
|---|---|
| **Accuracy** | 0.81+ |
| **ROC-AUC** | 0.74+ |
| **Precision (Churn)** | 0.70+ |
| **Recall (Churn)** | 0.60+ |
| **F1-Score (Churn)** | 0.65+ |

> *See `RESULTS.md` for detailed performance analysis and cross-model comparison*

### Random Forest (Baseline)

| Metric | Value |
|---|---|
| **Accuracy** | ~0.80 |
| **ROC-AUC** | ~0.72 |
| **Precision (Churn)** | 0.68+ |
| **Recall (Churn)** | 0.55+ |

**Why XGBoost + SMOTETomek wins:**
- Superior ROC-AUC (~0.74 vs ~0.72)
- Better recall on churners (catches more churners)
- Hybrid resampling (SMOTE + Tomek) more effective than class weighting alone

---

## 🔧 Feature Engineering

Engineered features include:

| Category | Features |
|---|---|
| **Overage & Usage** | `OverageFlag`, `HighOverage`, `RevenuePerMinute`, `RevenuePerRecurring` |
| **Trends** | `UsageDecline`, `RevenueDecline`, `DeclineBoth` |
| **Equipment** | `EquipmentAgeMonths`, `OldEquipment` |
| **Roaming** | `HighRoaming` |
| **Log Transforms** | `MonthlyRevenue_Log`, `MonthlyMinutes_Log`, `OverageMinutes_Log`, `RoamingCalls_Log` |
| **Interactions** | `Overage_x_Decline` |

See `PREPROCESSING.md` for detailed rationale.

---

## 📈 Key Results & Insights

1. **Class Imbalance Handling:** SMOTETomek outperforms simple class weighting
2. **Feature Importance:** Usage decline, revenue changes, and roaming are top predictors
3. **Holdout Prediction:** Model can be applied to holdout customers for churn risk scoring
4. **Production Ready:** Sub-100ms inference latency on CPU

See `RESULTS.md` for detailed analysis.

---

## 📚 Documentation

- **`DATASET.md`** — Dataset structure, statistics, class distribution
- **`PREPROCESSING.md`** — Feature engineering, imputation strategy, outlier handling
- **`MODELS.md`** — Model architectures, hyperparameters, training details
- **`RESULTS.md`** — Performance metrics, confusion matrices, feature importance
- **`DEPLOYMENT.md`** — Production deployment, inference pipeline, REST API

---

## 🏭 Deployment

For production deployment:

1. **Train final model** on full train set (01 → 03)
2. **Save model** using `xgb.save_model("xgb_final.json")`
3. **Batch prediction** on new customers
4. **REST API** wrapper (see `DEPLOYMENT.md`)

---

## 📦 Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
imbalanced-learn>=0.8.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

Install via:
```bash
pip install -r requirements.txt
```

---

## 👤 Contributors

- Niloy Sharma (102403422) — Thapar Institute of Engineering & Technology

## 📄 License

This project is created for academic purposes as part of the AI/ML course (UCS321) at Thapar Institute of Engineering & Technology.
