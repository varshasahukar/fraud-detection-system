"""
=============================================================
 FRAUD DETECTION - MODEL TRAINING SCRIPT
=============================================================

"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score
)
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────────────────────
# STEP 1: GENERATE SYNTHETIC DATA (mirrors Kaggle structure)
# ─────────────────────────────────────────────────────────────

def generate_credit_card_data(n_samples=10000, fraud_ratio=0.0017, random_state=42):
    """
    Simulate the Kaggle Credit Card Fraud dataset structure.
    V1-V28: PCA-transformed features (anonymized for privacy)
    Time: seconds elapsed since first transaction
    Amount: transaction amount in USD
    Class: 0 = legitimate, 1 = fraud
    """
    np.random.seed(random_state)

    n_fraud = max(50, int(n_samples * fraud_ratio * 100))  
    n_legit = n_samples - n_fraud

    # --- Legitimate transactions ---
    legit = np.random.randn(n_legit, 28)          # V1–V28: normal distribution
    legit_time   = np.random.uniform(0, 172800, n_legit)  # 0-48hrs in seconds
    legit_amount = np.abs(np.random.exponential(50, n_legit))  # small amounts typical

    # --- Fraudulent transactions (different statistical signature) ---
    fraud = np.random.randn(n_fraud, 28) * 1.5 + 0.5  # shifted mean & larger spread
    fraud_time   = np.random.uniform(0, 172800, n_fraud)
    fraud_amount = np.abs(np.random.exponential(200, n_fraud))  # frauds tend larger

    # Combine into DataFrames
    col_names = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]

    df_legit  = pd.DataFrame(
        np.column_stack([legit, legit_time, legit_amount]), columns=col_names
    )
    df_legit["Class"] = 0

    df_fraud  = pd.DataFrame(
        np.column_stack([fraud, fraud_time, fraud_amount]), columns=col_names
    )
    df_fraud["Class"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True).sample(frac=1, random_state=42)
    return df


# ─────────────────────────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess(df):
   
    scaler = StandardScaler()

    df = df.copy()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"]   = scaler.fit_transform(df[["Time"]])
    df.drop(["Amount", "Time"], axis=1, inplace=True)

    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y, scaler


# ─────────────────────────────────────────────────────────────
# STEP 3: HANDLE CLASS IMBALANCE WITH SMOTE
# ─────────────────────────────────────────────────────────────
def apply_smote(X_train, y_train):
    
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"  Before SMOTE: {dict(y_train.value_counts())}")
    print(f"  After  SMOTE: {{0: {(y_res==0).sum()}, 1: {(y_res==1).sum()}}}")
    return X_res, y_res


# ─────────────────────────────────────────────────────────────
# STEP 4: TRAIN MODELS
# ─────────────────────────────────────────────────────────────
def train_logistic_regression(X_train, y_train):

    model = LogisticRegression(
        max_iter=1000,        # enough iterations to converge
        class_weight="balanced",  # penalizes misclassifying minority class more
        random_state=42,
        C=0.1                 # regularization strength (prevents overfitting)
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    """
    RANDOM FOREST:
    - Ensemble of decision trees; each tree votes on the outcome
    - Handles non-linear patterns, interactions between features
    - More robust to outliers than Logistic Regression
    - n_estimators=100: 100 trees in the forest
    - max_depth=10: limits tree depth to prevent overfitting
    """
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1            # use all CPU cores
    )
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────────────────────
# STEP 5: EVALUATE — WHY RECALL MATTERS IN FRAUD
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, model_name):
    """

    - Precision = Of all transactions flagged as fraud, how many WERE fraud?
    - Recall    = Of all ACTUAL frauds, how many did we CATCH?

    In fraud detection, missing a real fraud (False Negative) is CATASTROPHIC:
    → Customer loses money, bank loses trust.

    A false alarm (False Positive) is annoying but recoverable:
    → Customer gets a call, verifies the transaction, moves on.

    So we optimize for HIGH RECALL — catch as many real frauds as possible,
    even if it means some false alarms.

    F1-Score = harmonic mean of Precision and Recall → balanced view.
    ROC-AUC  = area under the ROC curve → overall model discrimination ability.
    """
    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]  # probability of fraud

    precision   = precision_score(y_test, y_pred, zero_division=0)
    recall      = recall_score(y_test, y_pred, zero_division=0)
    f1          = f1_score(y_test, y_pred, zero_division=0)
    roc_auc     = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*50}")
    print(f"  Model: {model_name}")
    print(f"{'='*50}")
    print(f"  Precision : {precision:.4f}  ← of flagged frauds, % correct")
    print(f"  Recall    : {recall:.4f}  ← of real frauds, % we caught ⭐")
    print(f"  F1-Score  : {f1:.4f}  ← harmonic mean of P & R")
    print(f"  ROC-AUC   : {roc_auc:.4f}  ← overall discrimination power")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    print(f"  Confusion Matrix:\n  {confusion_matrix(y_test, y_pred)}")

    return {"precision": precision, "recall": recall, "f1": f1, "roc_auc": roc_auc}


# ─────────────────────────────────────────────────────────────
# STEP 6: PROBABILITY → RISK LEVEL CONVERSION
# ─────────────────────────────────────────────────────────────
def probability_to_risk(prob: float) -> str:
    """
    prob < 0.30  → LOW    (likely legitimate)
    prob < 0.70  → MEDIUM (review recommended)
    prob >= 0.70 → HIGH   (block / immediate review)
    """
    if prob < 0.30:
        return "LOW"
    elif prob < 0.70:
        return "MEDIUM"
    else:
        return "HIGH"


# ─────────────────────────────────────────────────────────────
# MAIN: TRAIN, EVALUATE, SAVE
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🔍 Generating synthetic credit card dataset...")
    df = generate_credit_card_data(n_samples=10000)
    print(f"  Total rows : {len(df)}")
    print(f"  Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")

    print("\n⚙️  Preprocessing...")
    X, y, scaler = preprocess(df)

    # Train / test split — stratify ensures both sets have same fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    print("\n🔁 Applying SMOTE to balance training data...")
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    print("\n🤖 Training Logistic Regression...")
    lr_model = train_logistic_regression(X_train_res, y_train_res)

    print("\n🌲 Training Random Forest...")
    rf_model = train_random_forest(X_train_res, y_train_res)

    print("\n📊 Evaluating both models on TEST data (real distribution):")
    lr_metrics = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # Pick the model with better F1 on the fraud class
    best_model      = rf_model if rf_metrics["f1"] >= lr_metrics["f1"] else lr_model
    best_model_name = "Random Forest" if rf_metrics["f1"] >= lr_metrics["f1"] else "Logistic Regression"
    print(f"\n✅ Best model: {best_model_name}")

    # Save artifacts so FastAPI can load them
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/fraud_model.pkl")
    joblib.dump(lr_model,   "models/lr_model.pkl")
    joblib.dump(rf_model,   "models/rf_model.pkl")
    joblib.dump(scaler,     "models/scaler.pkl")
    joblib.dump(list(X.columns), "models/feature_names.pkl")

    print("\n💾 Models saved to models/ directory.")
    print("🚀 Run: uvicorn app.main:app --reload   to start the API\n")
