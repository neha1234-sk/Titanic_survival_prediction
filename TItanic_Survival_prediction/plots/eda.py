"""
Titanic Survival Predictor - Exploratory Data Analysis
=======================================================
Run this to generate plots and summary stats before training.
Run: python eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("plots", exist_ok=True)

df = pd.read_csv("data/titanic.csv")

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(df.shape)
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print("\nSurvival rate:", df["Survived"].mean().round(3))

# ── Plot 1: Survival by Sex ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Titanic — Exploratory Data Analysis", fontsize=15, fontweight="bold")

survival_sex = df.groupby("Sex")["Survived"].mean()
axes[0, 0].bar(survival_sex.index, survival_sex.values, color=["#378ADD", "#D85A30"])
axes[0, 0].set_title("Survival rate by sex")
axes[0, 0].set_ylabel("Survival rate")
for i, v in enumerate(survival_sex.values):
    axes[0, 0].text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")

# ── Plot 2: Survival by Class ────────────────────────────────────────────────
survival_class = df.groupby("Pclass")["Survived"].mean()
axes[0, 1].bar([f"Class {c}" for c in survival_class.index],
               survival_class.values, color=["#639922", "#1D9E75", "#E24B4A"])
axes[0, 1].set_title("Survival rate by ticket class")
axes[0, 1].set_ylabel("Survival rate")
for i, v in enumerate(survival_class.values):
    axes[0, 1].text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")

# ── Plot 3: Age distribution ─────────────────────────────────────────────────
survived     = df[df["Survived"] == 1]["Age"].dropna()
not_survived = df[df["Survived"] == 0]["Age"].dropna()
axes[1, 0].hist(not_survived, bins=25, alpha=0.6, label="Did not survive", color="#E24B4A")
axes[1, 0].hist(survived,     bins=25, alpha=0.6, label="Survived",        color="#639922")
axes[1, 0].set_title("Age distribution by outcome")
axes[1, 0].set_xlabel("Age")
axes[1, 0].legend()

# ── Plot 4: Fare vs Survival ──────────────────────────────────────────────────
df_fare = df[df["Fare"] < 200]
axes[1, 1].scatter(df_fare[df_fare["Survived"] == 0]["Fare"],
                   np.random.uniform(0, 0.4, (df_fare["Survived"] == 0).sum()),
                   alpha=0.3, color="#E24B4A", label="Did not survive", s=15)
axes[1, 1].scatter(df_fare[df_fare["Survived"] == 1]["Fare"],
                   np.random.uniform(0.6, 1.0, (df_fare["Survived"] == 1).sum()),
                   alpha=0.3, color="#639922", label="Survived", s=15)
axes[1, 1].set_title("Fare vs survival (fare < £200)")
axes[1, 1].set_xlabel("Fare (£)")
axes[1, 1].set_yticks([0.2, 0.8])
axes[1, 1].set_yticklabels(["Did not survive", "Survived"])
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("plots/eda_overview.png", dpi=150, bbox_inches="tight")
print("\nSaved plots/eda_overview.png")

# ── Correlation heatmap ───────────────────────────────────────────────────────
num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
corr = df[num_cols].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            linewidths=0.5, square=True)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig("plots/correlation.png", dpi=150, bbox_inches="tight")
print("Saved plots/correlation.png")
plt.show()
