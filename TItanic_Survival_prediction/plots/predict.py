"""
Titanic Survival Predictor - Prediction Script
===============================================
Load the trained model and predict survival for new passengers.
Run: python predict.py
"""

import numpy as np
import pandas as pd
import joblib

# ── Load model ───────────────────────────────────────────────────────────────
model    = joblib.load("model/logistic_model.pkl")
scaler   = joblib.load("model/scaler.pkl")
FEATURES = joblib.load("model/features.pkl")

def build_features(pclass, sex, age, fare, sibsp, parch, embarked, title):
    family_size = sibsp + parch
    is_alone    = int(family_size == 0)
    fare_log    = np.log1p(fare)
    sex_enc     = int(sex.lower() == "female")
    pclass2     = int(pclass == 2)
    pclass3     = int(pclass == 3)
    emb_C       = int(embarked.upper() == "C")
    emb_Q       = int(embarked.upper() == "Q")

    # Normalize title to correct case
    title_map = {"mr": "Mr", "mrs": "Mrs", "miss": "Miss", "rare": "Rare",
                 "master": "Mr"}
    title = title_map.get(title.lower(), "Rare")

    title_Mr   = int(title == "Mr")
    title_Mrs  = int(title == "Mrs")
    title_Miss = int(title == "Miss")
    title_Rare = int(title == "Rare")

    row = {
        "Sex": sex_enc, "Age": age, "FareLog": fare_log,
        "FamilySize": family_size, "IsAlone": is_alone,
        "Pclass_2": pclass2, "Pclass_3": pclass3,
        "Embarked_C": emb_C, "Embarked_Q": emb_Q,
        "Title_Miss": title_Miss, "Title_Mr": title_Mr,
        "Title_Mrs": title_Mrs, "Title_Rare": title_Rare,
    }
    # Return as DataFrame to avoid feature name warning
    return pd.DataFrame([[row.get(f, 0) for f in FEATURES]], columns=FEATURES)

def predict_passenger(pclass, sex, age, fare, sibsp=0, parch=0,
                       embarked="S", title=None):
    if title is None:
        title = "Miss" if sex.lower() == "female" else "Mr"

    X    = build_features(pclass, sex, age, fare, sibsp, parch, embarked, title)
    X_sc = scaler.transform(X)
    prob = model.predict_proba(X_sc)[0, 1]
    return prob >= 0.5, round(prob * 100, 1)

# ── Example passengers ───────────────────────────────────────────────────────
examples = [
    dict(pclass=1, sex="female", age=28, fare=100, sibsp=0, parch=0, embarked="C", title="Mrs"),
    dict(pclass=3, sex="male",   age=22, fare=7,   sibsp=0, parch=0, embarked="S", title="Mr"),
    dict(pclass=2, sex="male",   age=8,  fare=30,  sibsp=1, parch=1, embarked="S", title="Rare"),
    dict(pclass=1, sex="male",   age=50, fare=80,  sibsp=1, parch=0, embarked="C", title="Mr"),
]

print("─" * 55)
print(f"{'Passenger':<25} {'Survived?':<12} {'Probability'}")
print("─" * 55)
for p in examples:
    survived, prob = predict_passenger(**p)
    label = "Yes" if survived else "No"
    desc  = f"P{p['pclass']} {p['title']} {p['sex']}, age {p['age']}"
    print(f"{desc:<25} {label:<12} {prob}%")
print("─" * 55)

# ── Interactive CLI ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nEnter passenger details (or press Ctrl+C to quit):\n")
    print("Tip: Title accepts mr / mrs / miss / rare (any case)\n")
    while True:
        try:
            pclass   = int(input("Ticket class (1/2/3): "))
            sex      = input("Sex (male/female): ").strip()
            age      = float(input("Age: "))
            fare     = float(input("Fare paid (£): "))
            sibsp    = int(input("Siblings/spouses aboard (0-8): "))
            parch    = int(input("Parents/children aboard (0-6): "))
            embarked = input("Embarked from S/C/Q: ").strip()
            title    = input("Title (Mr/Mrs/Miss/Rare): ").strip()

            survived, prob = predict_passenger(
                pclass, sex, age, fare, sibsp, parch, embarked, title
            )
            result = "SURVIVED" if survived else "DID NOT SURVIVE"
            print(f"\n→ {result} (probability: {prob}%)\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except ValueError as e:
            print(f"\nInvalid input: {e}. Please try again.\n")
