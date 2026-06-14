"""
Titanic Survival Predictor - Training Script
=============================================
Trains a Logistic Regression model on the Titanic dataset.
Run: python train.py
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import joblib
import os

# ── 1. Load data ────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("data/titanic.csv")
print(f"Dataset shape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# ── 2. Preprocessing ────────────────────────────────────────────────────────
print("\nPreprocessing...")

def preprocess(df):
    df = df.copy()

    # Fill missing values explicitly
    df["Age"]      = df["Age"].fillna(df["Age"].median())
    df["Fare"]     = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Cabin"]    = df["Cabin"].fillna("Unknown")

    # Feature engineering
    df["FamilySize"] = df["SibSp"] + df["Parch"]
    df["IsAlone"]    = (df["FamilySize"] == 0).astype(int)
    df["FareLog"]    = np.log1p(df["Fare"])

    # Extract title from name
    df["Title"] = df["Name"].str.extract(r' ([A-Za-z]+)\.', expand=False)
    df["Title"] = df["Title"].replace(
        ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
         "Major", "Rev", "Sir", "Jonkheer", "Dona"], "Rare"
    )
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Title"] = df["Title"].fillna("Rare")

    # Encode sex
    df["Sex"] = (df["Sex"] == "female").astype(int)

    # One-hot encode
    df = pd.get_dummies(df, columns=["Embarked", "Title"], drop_first=False)

    # Pclass dummies
    df["Pclass_2"] = (df["Pclass"] == 2).astype(int)
    df["Pclass_3"] = (df["Pclass"] == 3).astype(int)

    return df

df = preprocess(df)

# Select features
ALL_FEATURES = [
    "Sex", "Age", "FareLog", "FamilySize", "IsAlone",
    "Pclass_2", "Pclass_3",
    "Embarked_C", "Embarked_Q",
    "Title_Miss", "Title_Mr", "Title_Mrs", "Title_Rare"
]

# Keep only columns that exist in this dataset
FEATURES = [f for f in ALL_FEATURES if f in df.columns]
print(f"Features used: {FEATURES}")

X = df[FEATURES]
y = df["Survived"]

# Final NaN check and impute as safety net
if X.isnull().any().any():
    print(f"Warning: NaNs found in features, imputing...")
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES)

print(f"NaN count after preprocessing: {X.isnull().sum().sum()}")

# ── 3. Split ────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 4. Scale ────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 5. Train ────────────────────────────────────────────────────────────────
print("\nTraining Logistic Regression...")
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_sc, y_train)

# ── 6. Evaluate ─────────────────────────────────────────────────────────────
y_pred  = model.predict(X_test_sc)
y_proba = model.predict_proba(X_test_sc)[:, 1]

print("\n── Results ──────────────────────────────")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")

cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5, scoring="accuracy")
print(f"CV Accuracy (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Did not survive", "Survived"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFeature Coefficients:")
coef_df = pd.DataFrame({
    "Feature": FEATURES,
    "Coefficient": model.coef_[0]
}).sort_values("Coefficient", ascending=False)
print(coef_df.to_string(index=False))

# ── 7. Save model ────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model,   "model/logistic_model.pkl")
joblib.dump(scaler,  "model/scaler.pkl")
joblib.dump(FEATURES,"model/features.pkl")
print("\nModel saved to model/")
