# Models — Architecture & Training

## Overview

Two models are trained and compared:
1. **Random Forest** (baseline, simple)
2. **XGBoost + SMOTETomek** (production, state-of-the-art)

---

## Model 1: Random Forest (Baseline)

### Architecture

```
RandomForestClassifier(
    n_estimators        = 800,
    max_depth           = None,         # unlimited depth
    min_samples_split   = 2,
    min_samples_leaf    = 1,
    class_weight        = "balanced",   # handles imbalance via weights
    n_jobs              = -1,           # parallel processing
    random_state        = 42
)
```

### Why These Parameters?

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 800 | Enough trees for stable ensemble; diminishing returns beyond this |
| `max_depth` | None | Allow full-depth trees; randomness & bagging prevent overfitting |
| `class_weight` | "balanced" | Penalizes false negatives on minority class (Churn) |
| `n_jobs` | -1 | Use all CPU cores for speed |

### Training

```python
rf_model.fit(X_train, y_train)
```

- Trains on original unbalanced training data
- Class weights handle imbalance (minority class penalized more)
- No resampling

### Expected Performance

| Metric | Value |
|---|---|
| Accuracy | ~0.80 |
| ROC-AUC | ~0.72 |
| Recall (Churn) | ~0.55 |

---

## Model 2: XGBoost + SMOTETomek (Production)

### Architecture

```
XGBClassifier(
    n_estimators        = 500,
    max_depth           = 7,            # shallow trees prevent overfitting
    learning_rate       = 0.03,         # slow learning for better generalization
    subsample           = 0.80,         # row subsampling
    colsample_bytree    = 0.75,         # column subsampling
    min_child_weight    = 5,            # regularization
    gamma               = 0.1,          # split regularization
    objective           = "binary:logistic",
    eval_metric         = "auc",
    random_state        = 42,
    n_jobs              = -1
)
```

### Why These Parameters?

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 500 | Standard for XGBoost; more trees than RF due to shallow depth |
| `max_depth` | 7 | Shallow trees reduce overfitting; deeper than default (5) for signal |
| `learning_rate` | 0.03 | Slow learning forces model to use more trees, better generalization |
| `subsample` | 0.80 | Row subsampling: helps prevent overfitting |
| `colsample_bytree` | 0.75 | Column subsampling: reduces feature redundancy |
| `min_child_weight` | 5 | Penalizes small leaf nodes; prevents memorization |
| `gamma` | 0.1 | Regularization: penalizes splits with small gain |

### Data Preparation: SMOTETomek Resampling

Before training, **training data only** is resampled:

```python
smote_tomek = SMOTETomek(random_state=42)
X_train_res, y_train_res = smote_tomek.fit_resample(X_train, y_train)
```

**What SMOTETomek does:**

1. **SMOTE phase:** Oversamples minority class (Churn) by generating synthetic examples
   - Interpolation between nearby minority samples
   - Increases minority class from ~27% → ~50%

2. **Tomek Links phase:** Removes borderline examples
   - Cleans up overlapping regions between classes
   - Improves decision boundary

**Result:** Balanced training set (~50% churn ratio), more robust model

**Important:** Resampling applied to **training set only**. Test set remains original (unbalanced) for realistic evaluation.

### Training

```python
xgb.fit(X_train_res, y_train_res)
```

- Trains on resampled training data (balanced)
- XGBoost optimizes on AUC metric
- No scale_pos_weight needed (resampling handles balance)

### Expected Performance

| Metric | Value |
|---|---|
| Accuracy | ~0.81 |
| ROC-AUC | 0.74+ |
| Recall (Churn) | ~0.62+ |
| Precision (Churn) | ~0.70+ |

---

## Model Comparison

| Aspect | Random Forest | XGBoost + SMOTETomek |
|---|---|---|
| **Accuracy** | ~0.80 | ~0.81 |
| **ROC-AUC** | ~0.72 | 0.74+ |
| **Recall (Churn)** | ~0.55 | ~0.62+ |
| **Precision (Churn)** | ~0.68 | ~0.70+ |
| **Imbalance Handling** | Class weighting | SMOTETomek |
| **Training Time** | Fast | Fast |
| **Interpretability** | High | Medium |
| **Robustness** | Good | Better |
| **Production Ready** | ✓ | ✓✓ (recommended) |

**Why XGBoost + SMOTETomek wins:**

1. **Better ROC-AUC** (0.74 vs 0.72) — Captures more churners
2. **Higher recall** (~0.62 vs ~0.55) — Catches 7% more churners
3. **Hybrid resampling** — SMOTETomek more effective than simple class weighting
4. **Gradient boosting** — Sequential error correction beats bagging alone

---

## Feature Importance (XGBoost)

Top features (by gain) typically include:

1. `PercChangeRevenues` / `RevenueDecline` — Strong signal
2. `PercChangeMinutes` / `UsageDecline` — Strong signal
3. `MonthlyRevenue` / `MonthlyRevenue_Log` — Base signal
4. `OverageMinutes` / `OverageFlag` — Behavioral signal
5. `TotalRecurringCharge` — Commitment signal

See output `xgb_smote_feature_importance.png` for full ranking.

---

## Hyperparameter Tuning

Current hyperparameters are **well-tuned but not exhaustively searched**. Further improvements possible via:

- GridSearchCV (exhaustive search)
- RandomizedSearchCV (random sampling)
- Bayesian optimization (Hyperopt, Optuna)

Trade-off: Tuning cost vs. marginal improvement. Current model achieves strong baseline.

---

## Cross-Validation

The pipeline uses a **simple 80/20 train/test split** (not k-fold CV). For production, consider:

```python
from sklearn.model_selection import StratifiedKFold

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for train_idx, val_idx in kfold.split(X_train, y_train):
    # Train & validate on each fold
```

Benefits: More robust evaluation, better uncertainty estimates.

---

## Regularization Strategy

Both models employ regularization to prevent overfitting:

**Random Forest:**
- Ensemble diversity (bagging)
- Max depth control (implicit)
- Class weighting (penalizes errors on minority)

**XGBoost:**
- Shallow trees (max_depth=7)
- Subsampling (rows & columns)
- Regularization parameters (min_child_weight, gamma)
- Learning rate (slow learning)

---

## Output Models

After training, models can be saved:

```python
# Random Forest
import joblib
joblib.dump(rf_model, 'rf_model.pkl')

# XGBoost
xgb.save_model('xgb_model.json')
```

For deployment, see `DEPLOYMENT.md`.
