# -*- coding: utf-8 -*-
"""
02_random_forest.py
────────────────────────────────────────────────────────────────
Cell2Cell Churn Prediction — Random Forest Classifier
────────────────────────────────────────────────────────────────
Requires processed CSVs from 01_preprocessing.py.

Model config:
  - n_estimators  : 800
  - class_weight  : balanced  (handles churn imbalance without resampling)
  - max_depth     : None (full depth)
  - min_samples_split / leaf : 2 / 1

Outputs (printed):
  - Accuracy, Precision, Recall, F1, ROC-AUC
  - Full classification report
  - Confusion matrix (console)
  - ROC curve plot (displayed)

Usage:
  python 02_random_forest.py
────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)

# ─── Load Processed Data ─────────────────────────────────────────
X_train = pd.read_csv("X_train_processed.csv")
X_test  = pd.read_csv("X_test_processed.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()
y_test  = pd.read_csv("y_test.csv").values.ravel()

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)

# ─── Model ───────────────────────────────────────────────────────
rf_model = RandomForestClassifier(
    n_estimators=800,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",   # handles class imbalance
    n_jobs=-1,
    random_state=42,
)

print("\nTraining Random Forest...")
rf_model.fit(X_train, y_train)

# ─── Predictions ─────────────────────────────────────────────────
y_pred  = rf_model.predict(X_test)
y_proba = rf_model.predict_proba(X_test)[:, 1]

# ─── Metrics ─────────────────────────────────────────────────────
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
roc  = roc_auc_score(y_test, y_proba)

print("\n" + "=" * 50)
print("RANDOM FOREST PERFORMANCE")
print("=" * 50)
print("Accuracy :", round(acc,  4))
print("Precision:", round(prec, 4))
print("Recall   :", round(rec,  4))
print("F1-score :", round(f1,   4))
print("ROC-AUC  :", round(roc,  4))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

# ─── ROC Curve ───────────────────────────────────────────────────
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("Random Forest — ROC Curve")
plt.tight_layout()
plt.savefig("rf_roc_curve.png", dpi=150)
plt.show()
print("ROC curve saved to rf_roc_curve.png")
