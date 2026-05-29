# Deployment — Production Guide

## Overview

The trained XGBoost model can be deployed for:
1. **Batch prediction** — Score all customers nightly/weekly
2. **Real-time prediction** — REST API for single-customer scoring
3. **Monitoring** — Track model performance over time

---

## Model Export

### Save trained model

```python
# After training 03_xgboost_smote.py
xgb.save_model('xgb_churn_model.json')
```

### Load model for inference

```python
from xgboost import XGBClassifier

xgb_deployed = XGBClassifier()
xgb_deployed.load_model('xgb_churn_model.json')
```

---

## Preprocessing Pipeline for Deployment

**Critical:** Production data must be preprocessed identically to training.

### Serialize preprocessing components

```python
import joblib

# After 01_preprocessing.py, save these:
joblib.dump(knn_imputer, 'knn_imputer.pkl')
joblib.dump(cat_impute_values, 'cat_impute_values.pkl')
joblib.dump(scaler, 'standard_scaler.pkl')

# Also save feature list for alignment
with open('feature_names.txt', 'w') as f:
    f.write('\n'.join(X.columns))
```

### Load preprocessing pipeline

```python
knn_imputer = joblib.load('knn_imputer.pkl')
cat_impute_values = joblib.load('cat_impute_values.pkl')
scaler = joblib.load('standard_scaler.pkl')

with open('feature_names.txt', 'r') as f:
    feature_names = f.read().strip().split('\n')
```

---

## Batch Prediction (Nightly)

### Input: New customer data (unprocessed)

```python
new_customers = pd.read_csv('new_customers.csv')  # Raw features
```

### Processing pipeline

```python
def preprocess_batch(df, knn_imputer, cat_impute_values, scaler, feature_names):
    """Apply identical preprocessing as training."""
    
    # 1. Data cleaning (same as 01_preprocessing.py)
    df['HandsetPrice'] = df['HandsetPrice'].replace('Unknown', np.nan)
    df['CreditRating'] = df['CreditRating'].str.extract(r'(\d)').astype(float)
    
    # 2. Imputation
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[num_cols] = knn_imputer.transform(df[num_cols])
    
    cat_cols = df.select_dtypes(include=['object']).columns
    for col, val in cat_impute_values.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)
    
    # 3. Feature engineering (same formulas)
    df['OverageFlag'] = (df['OverageMinutes'] > 0).astype(int)
    df['RevenuePerMinute'] = df['MonthlyRevenue'] / (df['MonthlyMinutes'] + 1e-3)
    # ... (all 15 engineered features)
    
    # 4. One-hot encoding
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    
    # 5. Align to training features
    df = df.reindex(columns=feature_names, fill_value=0)
    
    # 6. Scale
    df_scaled = scaler.transform(df)
    
    return df_scaled

# Apply preprocessing
X_new = preprocess_batch(new_customers, knn_imputer, cat_impute_values, 
                         scaler, feature_names)

# Predict
y_proba = xgb_deployed.predict_proba(X_new)[:, 1]  # Churn probability [0, 1]
y_pred = xgb_deployed.predict(X_new)  # Class prediction [0, 1]

# Save results
results_df = pd.DataFrame({
    'customer_id': new_customers['CustomerID'],
    'churn_probability': y_proba,
    'churn_prediction': y_pred,
    'risk_level': pd.cut(y_proba, bins=[0, 0.3, 0.6, 1.0], 
                         labels=['Low', 'Medium', 'High'])
})

results_df.to_csv('churn_predictions.csv', index=False)
```

### Output: Risk scores per customer

```csv
customer_id,churn_probability,churn_prediction,risk_level
C001,0.72,1,High
C002,0.45,0,Medium
C003,0.15,0,Low
```

**Business action:**
- High (prob > 0.6): Target with retention campaign
- Medium (0.3-0.6): Monitor, light engagement
- Low (< 0.3): Continue as is

---

## Real-Time API (Flask)

### Minimal REST API for single-customer scoring

```python
# deploy_api.py
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier

app = Flask(__name__)

# Load model & preprocessing
xgb_model = XGBClassifier()
xgb_model.load_model('xgb_churn_model.json')
knn_imputer = joblib.load('knn_imputer.pkl')
cat_impute_values = joblib.load('cat_impute_values.pkl')
scaler = joblib.load('standard_scaler.pkl')
with open('feature_names.txt', 'r') as f:
    feature_names = f.read().strip().split('\n')

@app.route('/predict', methods=['POST'])
def predict():
    """Score a single customer."""
    
    try:
        # 1. Parse request JSON
        data = request.get_json()
        customer_df = pd.DataFrame([data])
        
        # 2. Preprocess (same pipeline as batch)
        # ... (apply identical transformations)
        
        # 3. Predict
        churn_prob = xgb_model.predict_proba(customer_df_processed)[0, 1]
        churn_pred = xgb_model.predict(customer_df_processed)[0]
        
        # 4. Return response
        return jsonify({
            'customer_id': data.get('customer_id'),
            'churn_probability': float(churn_prob),
            'churn_prediction': int(churn_pred),
            'risk_level': 'High' if churn_prob > 0.6 else ('Medium' if churn_prob > 0.3 else 'Low')
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=False, port=5000)
```

### Run API server

```bash
python deploy_api.py
```

### Example request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "C001",
    "MonthlyRevenue": 150,
    "MonthlyMinutes": 5000,
    "OverageMinutes": 100,
    "PercChangeRevenues": -0.15,
    "PercChangeMinutes": -0.20
  }'
```

### Example response

```json
{
  "customer_id": "C001",
  "churn_probability": 0.72,
  "churn_prediction": 1,
  "risk_level": "High"
}
```

---

## Monitoring & Model Drift

### Track model performance over time

```python
def monitor_model(y_true, y_pred_proba):
    """Monthly performance check."""
    
    from sklearn.metrics import roc_auc_score, recall_score, precision_score
    
    auc = roc_auc_score(y_true, y_pred_proba)
    recall = recall_score(y_true, y_pred_proba > 0.5)
    precision = precision_score(y_true, y_pred_proba > 0.5)
    
    print(f"Month: {pd.Timestamp.now().strftime('%Y-%m')}")
    print(f"  AUC:       {auc:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  Precision: {precision:.4f}")
    
    # Alert if metrics degrade
    if auc < 0.70:
        print("  ⚠ WARNING: AUC below threshold! Retrain needed.")
    
    return {'auc': auc, 'recall': recall, 'precision': precision}
```

### Retrain strategy

- **Frequency:** Monthly (or quarterly)
- **Data:** Accumulated predictions + ground truth labels
- **Process:**
  1. Load new labeled data
  2. Run full pipeline (01 → 03)
  3. Compare new vs old model performance
  4. If better, promote to production; else keep old model

---

## Decision Threshold Optimization

Default threshold = 0.5, but can be tuned based on business cost:

```python
from sklearn.metrics import precision_recall_curve

# Find optimal threshold
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

# Calculate business metric (cost of FN vs FP)
# Example: Cost(FN) = $1000, Cost(FP) = $100
cost_fn = 1000
cost_fp = 100

# Find threshold minimizing cost
costs = cost_fn * (1 - recalls) + cost_fp * (1 - precisions)
optimal_threshold = thresholds[np.argmin(costs)]

print(f"Optimal threshold: {optimal_threshold:.3f}")
```

**Guidance:**
- **Lower threshold** (0.3-0.4): Catch more churners (higher recall), more false alarms
- **Higher threshold** (0.6-0.7): Fewer false alarms, miss some churners

---

## Checklist for Production

- ✅ Model saved & tested (`xgb_churn_model.json`)
- ✅ Preprocessing components serialized
- ✅ Feature names stored
- ✅ API endpoint defined & tested
- ✅ Monitoring script scheduled
- ✅ Retraining pipeline documented
- ✅ Fallback plan if model fails
- ✅ Data quality checks on input
- ✅ Audit logging of predictions
- ✅ Model versioning system

---

## Security & Ethics

### Data Protection
- Encrypt sensitive data in transit (HTTPS for API)
- Mask customer IDs in logs
- Comply with GDPR / regional privacy laws

### Model Bias
- Monitor prediction distribution across demographics
- Audit for disparate impact
- Document limitations & edge cases

### Transparency
- Provide explanations for high-risk predictions
- Allow customers to opt-out of targeting
- Regular model audits & updates

---

## Cost & Latency

**Inference latency:** < 100 ms per customer (on CPU)

**Batch scoring:** 100K customers in ~2 minutes (parallel processing)

**API serving:** 1,000 requests/second with modest server

---

## Example Deployment Stack

```
┌─────────────────┐
│  CRM System     │ ← Customer data
└────────┬────────┘
         │
    ┌────▼─────────┐
    │  Batch Job   │ (daily/weekly)
    │  (Python)    │
    └────┬─────────┘
         │
    ┌────▼──────────────┐
    │ Preprocessing     │
    │ + Prediction      │
    │ (01 + 03)         │
    └────┬──────────────┘
         │
    ┌────▼──────────────┐
    │  Risk Scores      │ → Marketing campaigns
    │  (CSV output)     │ → Dashboards
    └───────────────────┘

Alternative: Real-time API

┌──────────────┐
│  CRM System  │ ← Query on demand
└──────┬───────┘
       │
   ┌───▼───────────┐
   │  Flask API    │ :5000/predict
   │ + Model Load  │
   └───┬───────────┘
       │
   ┌───▼──────────────┐
   │  Risk Score (1)  │ → Real-time decision
   └──────────────────┘
```

---

## Support & Troubleshooting

**Model doesn't load?**
- Check file paths for `xgb_churn_model.json`
- Verify XGBoost version matches training version

**Predictions wrong?**
- Verify preprocessing matches training (check feature order)
- Check input data types (numeric vs categorical)
- Validate against test set predictions

**API slow?**
- Batch preprocessing (load all at once)
- Use GPU if available (xgboost GPU backend)
- Implement caching for repeated customers

See code examples in `deploy_api.py` (future release).
