"""
Titanic Survival Predictor - Model Comparison
==============================================
Compares Logistic Regression, Random Forest, and more.
Run: python compare_models.py
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ── Load & preprocess ─────────────────────────────────────────────────────────
df = pd.read_csv("data/titanic.csv")

def preprocess(df):
    df = df.copy()
    df["Age"]      = df["Age"].fillna(df["Age"].median())
    df["Fare"]     = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Cabin"]    = df["Cabin"].fillna("Unknown")
    df["FamilySize"] = df["SibSp"] + df["Parch"]
    df["IsAlone"]    = (df["FamilySize"] == 0).astype(int)
    df["FareLog"]    = np.log1p(df["Fare"])
    df["Title"]      = df["Name"].str.extract(r' ([A-Za-z]+)\.', expand=False)
    df["Title"]      = df["Title"].replace(
        ["Lady","Countess","Capt","Col","Don","Dr","Major","Rev","Sir","Jonkheer","Dona"],"Rare")
    df["Title"]      = df["Title"].replace({"Mlle":"Miss","Ms":"Miss","Mme":"Mrs"})
    df["Title"]      = df["Title"].fillna("Rare")
    df["Sex"]        = (df["Sex"] == "female").astype(int)
    df = pd.get_dummies(df, columns=["Embarked","Title"], drop_first=False)
    df["Pclass_2"]   = (df["Pclass"] == 2).astype(int)
    df["Pclass_3"]   = (df["Pclass"] == 3).astype(int)
    return df

df = preprocess(df)

ALL_FEATURES = [
    "Sex","Age","FareLog","FamilySize","IsAlone","Pclass_2","Pclass_3",
    "Embarked_C","Embarked_Q","Title_Miss","Title_Mr","Title_Mrs","Title_Rare"
]
FEATURES = [f for f in ALL_FEATURES if f in df.columns]

X = df[FEATURES]
y = df["Survived"]

# Safety impute
if X.isnull().any().any():
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      random_state=42, stratify=y)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
X_sc       = scaler.transform(X)

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, random_state=42),
    "SVM (RBF kernel)":    SVC(probability=True, random_state=42),
}

print(f"{'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10} {'CV Mean':>10} {'CV Std':>10}")
print("─" * 70)

results = {}
for name, clf in models.items():
    clf.fit(X_train_sc, y_train)
    y_pred  = clf.predict(X_test_sc)
    y_proba = clf.predict_proba(X_test_sc)[:, 1]
    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)
    cv   = cross_val_score(clf, X_sc, y, cv=5, scoring="accuracy")
    results[name] = {"accuracy": acc, "auc": auc, "cv_mean": cv.mean(), "cv_std": cv.std()}
    print(f"{name:<25} {acc:>10.4f} {auc:>10.4f} {cv.mean():>10.4f} {cv.std():>10.4f}")

best = max(results, key=lambda k: results[k]["cv_mean"])
print(f"\nBest model: {best} (CV accuracy: {results[best]['cv_mean']:.4f})")

# ── Feature importance (Random Forest) ───────────────────────────────────────
rf = models["Random Forest"]
importance = pd.DataFrame({
    "Feature":    FEATURES,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nRandom Forest — Feature Importances:")
print(importance.to_string(index=False))
