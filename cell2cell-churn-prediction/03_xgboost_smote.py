# -*- coding: utf-8 -*-
"""
03_xgboost_smote.py
────────────────────────────────────────────────────────────────
Cell2Cell Churn Prediction — XGBoost + SMOTETomek (Best Model)
────────────────────────────────────────────────────────────────
Requires processed CSVs from 01_preprocessing.py.

Pipeline:
  1. Apply SMOTETomek on training data only
     (oversamples minority class + cleans borderline examples)
  2. Train XGBoost on resampled data
  3. Evaluate on original (unmodified) test set

Model config:
  - n_estimators    : 500
  - max_depth       : 7
  - learning_rate   : 0.03
  - subsample       : 0.80
  - colsample_bytree: 0.75
  - min_child_weight: 5
  - gamma           : 0.1

Outputs (plots saved as PNG):
  - xgb_smote_confusion_matrix.png
  - xgb_smote_roc_curve.png
  - xgb_smote_pr_curve.png
  - xgb_smote_feature_importance.png

Usage:
  python 03_xgboost_smote.py
────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier, plot_importance
from imblearn.combine import SMOTETomek

# ─── 1. Load Processed Data ──────────────────────────────────────
print("Loading processed data...")
X_train = pd.read_csv("X_train_processed.csv")
X_test  = pd.read_csv("X_test_processed.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()
y_test  = pd.read_csv("y_test.csv").values.ravel()

print(f"X_train: {X_train.shape} | y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}  | y_test:  {y_test.shape}")

# ─── 2. SMOTETomek Resampling (train only) ───────────────────────
print("\nApplying SMOTETomek resampling...")
smote_tomek = SMOTETomek(random_state=42)
X_train_res, y_train_res = smote_tomek.fit_resample(X_train, y_train)

print(f"Resampled X_train: {X_train_res.shape}")
print(f"Churn ratio after resampling: {np.mean(y_train_res):.4f}  (target ~0.5)")

# ─── 3. XGBoost Model ────────────────────────────────────────────
xgb = XGBClassifier(
    n_estimators=500,
    max_depth=7,
    learning_rate=0.03,
    subsample=0.80,
    colsample_bytree=0.75,
    min_child_weight=5,
    gamma=0.1,
    objective="binary:logistic",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

print("\nTraining XGBoost on resampled data...")
xgb.fit(X_train_res, y_train_res)

# ─── 4. Evaluation ───────────────────────────────────────────────
y_pred  = xgb.predict(X_test)
y_proba = xgb.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("\n" + "=" * 60)
print("XGBoost + SMOTETomek  RESULTS")
print("=" * 60)
print(f"Accuracy : {acc:.4f}")
print(f"ROC-AUC  : {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"], digits=4))

# ─── 5. Confusion Matrix ─────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"],
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix — XGBoost + SMOTETomek")
plt.tight_layout()
plt.savefig("xgb_smote_confusion_matrix.png", dpi=150)
plt.show()

# ─── 6. ROC Curve ────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}", linewidth=2)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — XGBoost + SMOTETomek")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("xgb_smote_roc_curve.png", dpi=150)
plt.show()

# ─── 7. Precision-Recall Curve ───────────────────────────────────
prec, rec, _ = precision_recall_curve(y_test, y_proba)
plt.figure(figsize=(7, 6))
plt.plot(rec, prec, label="PR Curve", linewidth=2)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve — XGBoost + SMOTETomek")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("xgb_smote_pr_curve.png", dpi=150)
plt.show()

# ─── 8. Feature Importance (Top 15 by Gain) ──────────────────────
plt.figure(figsize=(10, 8))
plot_importance(xgb, max_num_features=15, importance_type="gain",
                title="Top 15 Features by Gain", show_values=True)
plt.tight_layout()
plt.savefig("xgb_smote_feature_importance.png", dpi=150)
plt.show()

print("\nAll plots saved.")
print("Done! Best model: XGBoost + SMOTETomek")
