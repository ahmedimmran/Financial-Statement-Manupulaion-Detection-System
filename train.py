# train.py  —  Run once before starting app.py
# Usage: python train.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

FEATURES = ['DSRI', 'GMI', 'AQI', 'SGI', 'DEPI', 'SGAI', 'LVGI', 'TATA']

df = pd.read_csv('financial_data.csv')
print(f"Training on {len(df)} companies")
print(f"  Fraud: {(df.Label=='Fraud').sum()}  |  Legit: {(df.Label=='Legit').sum()}")

X = df[FEATURES]
y = (df['Label'] == 'Fraud').astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=100, max_depth=3,
    min_samples_leaf=5, random_state=42
)
model.fit(X_train, y_train)

cv_acc = cross_val_score(model, X, y, cv=5, scoring='accuracy')
cv_auc = cross_val_score(model, X, y, cv=5, scoring='roc_auc')

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

print(f"\nCross-Val Accuracy : {cv_acc.mean():.2%}  ±{cv_acc.std():.2%}")
print(f"Cross-Val AUC-ROC  : {cv_auc.mean():.2%}  ±{cv_auc.std():.2%}")
print(f"Confusion Matrix   → TN:{cm[0,0]} FP:{cm[0,1]} FN:{cm[1,0]} TP:{cm[1,1]}")

pd.DataFrame([{
    'accuracy':  round(cv_acc.mean(), 4),
    'auc_roc':   round(cv_auc.mean(), 4),
    'total':     len(df),
    'fraud':     int((df.Label=='Fraud').sum()),
    'legit':     int((df.Label=='Legit').sum()),
    'TN': int(cm[0,0]), 'FP': int(cm[0,1]),
    'FN': int(cm[1,0]), 'TP': int(cm[1,1])
}]).to_csv('model_info.csv', index=False)

pd.DataFrame({
    'Feature':    FEATURES,
    'Importance': [round(v, 4) for v in model.feature_importances_]
}).sort_values('Importance', ascending=False).to_csv('feature_importance.csv', index=False)

print("\nSaved model_info.csv and feature_importance.csv")
print("Done — now run: streamlit run app.py")
