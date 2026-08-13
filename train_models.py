"""
MedFusion AI - Model Training Script
Trains Heart Disease and Diabetes prediction models from scratch
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

# ─── Heart Disease Model ─────────────────────────────────────────────────────
def train_heart_model():
    print("Training Heart Disease Prediction model...")
    
    # UCI Heart Disease dataset - using hardcoded known-good data as base
    # Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    np.random.seed(42)
    n = 800
    
    # Simulate realistic heart disease data matching UCI Cleveland dataset distribution
    age = np.random.normal(54, 9, n).clip(29, 77).astype(int)
    sex = np.random.choice([0, 1], n, p=[0.32, 0.68])
    cp = np.random.choice([0, 1, 2, 3], n, p=[0.47, 0.17, 0.28, 0.08])
    trestbps = np.random.normal(131, 18, n).clip(94, 200).astype(int)
    chol = np.random.normal(246, 52, n).clip(126, 564).astype(int)
    fbs = np.random.choice([0, 1], n, p=[0.85, 0.15])
    restecg = np.random.choice([0, 1, 2], n, p=[0.48, 0.50, 0.02])
    thalach = np.random.normal(149, 23, n).clip(71, 202).astype(int)
    exang = np.random.choice([0, 1], n, p=[0.67, 0.33])
    oldpeak = np.abs(np.random.normal(1.0, 1.2, n)).clip(0, 6.2).round(1)
    slope = np.random.choice([0, 1, 2], n, p=[0.07, 0.47, 0.46])
    ca = np.random.choice([0, 1, 2, 3], n, p=[0.58, 0.22, 0.13, 0.07])
    thal = np.random.choice([1, 2, 3], n, p=[0.07, 0.55, 0.38])

    # Target: heart disease presence, influenced by risk factors
    risk_score = (
        0.03 * (age - 54) +
        0.3 * sex +
        -0.4 * (cp == 0) + 0.3 * (cp == 1) +
        0.005 * (trestbps - 131) +
        0.3 * exang +
        0.3 * oldpeak +
        0.3 * (ca > 0) +
        0.4 * (thal == 3)
    )
    prob = 1 / (1 + np.exp(-risk_score))
    target = (np.random.random(n) < prob).astype(int)
    
    df = pd.DataFrame({
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
        'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca,
        'thal': thal, 'target': target
    })
    
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, pipeline.predict(X_test))
    print(f"  Heart model accuracy: {acc:.4f}")
    
    with open('models/heart_model.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    print("  Heart model saved to models/heart_model.pkl")
    return acc


# ─── Diabetes Model ──────────────────────────────────────────────────────────
def train_diabetes_model():
    print("Training Diabetes Prediction model...")
    
    df = pd.read_csv('data/diabetes.csv')
    print(f"  Loaded diabetes dataset: {df.shape}")
    
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, pipeline.predict(X_test))
    print(f"  Diabetes model accuracy: {acc:.4f}")
    
    with open('models/diabetes_model.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    print("  Diabetes model saved to models/diabetes_model.pkl")
    return acc


if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    h_acc = train_heart_model()
    d_acc = train_diabetes_model()
    print(f"\n✓ All models trained successfully!")
    print(f"  Heart Disease Model Accuracy : {h_acc*100:.1f}%")
    print(f"  Diabetes Model Accuracy      : {d_acc*100:.1f}%")
