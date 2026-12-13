import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load Dataset ────────────────────────────────────────────────
dataset_path = os.path.join(BASE_DIR, 'water_quality_dataset.csv')

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset not found at '{dataset_path}'.\n"
        "Please place 'water_quality_dataset.csv' in the project folder and re-run."
    )

df = pd.read_csv(dataset_path)
print(f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Potable: {df['Potability'].sum()} ({df['Potability'].mean()*100:.1f}%)")

# ── Features & Target ───────────────────────────────────────────
X = df.drop('Potability', axis=1)
y = df['Potability']

# ── Train / Test Split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Scaling ─────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── Random Forest Model ─────────────────────────────────────────
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

# ── Evaluation ──────────────────────────────────────────────────
y_pred   = rf_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── Save Artifacts ──────────────────────────────────────────────
feature_names = X.columns.tolist()
feat_imp      = dict(zip(feature_names, rf_model.feature_importances_.tolist()))

with open(os.path.join(BASE_DIR, 'model.pkl'), 'wb') as f:
    pickle.dump(rf_model, f)

with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

with open(os.path.join(BASE_DIR, 'feature_importance.json'), 'w') as f:
    json.dump(feat_imp, f)

stats = {
    col: {
        'min':  float(X[col].min()),
        'max':  float(X[col].max()),
        'mean': float(X[col].mean()),
        'std':  float(X[col].std()),
    }
    for col in feature_names
}

with open(os.path.join(BASE_DIR, 'stats.json'), 'w') as f:
    json.dump({'stats': stats, 'accuracy': accuracy, 'features': feature_names}, f)

print("\nModel and assets saved successfully!")
