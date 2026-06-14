# Titanic Survival Predictor — ML Project

An intermediate-level machine learning project using the Titanic dataset.
Covers the full ML pipeline: EDA → preprocessing → training → evaluation → prediction.

---

## Project Structure

```
titanic_ml_project/
├── data/
│   └── titanic.csv          ← Download from Kaggle (see below)
├── model/                   ← Auto-created by train.py
│   ├── logistic_model.pkl
│   ├── scaler.pkl
│   └── features.pkl
├── plots/                   ← Auto-created by eda.py
├── eda.py                   ← Step 1: Exploratory data analysis
├── train.py                 ← Step 2: Train logistic regression
├── compare_models.py        ← Step 3: Compare multiple algorithms
├── predict.py               ← Step 4: Predict new passengers
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the dataset
Download `train.csv` from Kaggle:
https://www.kaggle.com/competitions/titanic/data

Rename it to `titanic.csv` and place it in the `data/` folder.

---

## Run the project

### Step 1 — Explore the data
```bash
python eda.py
```
Generates plots in `plots/` — survival rates by sex, class, age, and fare.

### Step 2 — Train the model
```bash
python train.py
```
Trains a Logistic Regression model, prints accuracy + ROC-AUC, saves model to `model/`.

### Step 3 — Compare algorithms
```bash
python compare_models.py
```
Benchmarks Logistic Regression, Random Forest, Gradient Boosting, and SVM side by side.

### Step 4 — Make predictions
```bash
python predict.py
```
Loads the saved model and runs an interactive CLI to predict survival for any passenger.

---

## Key concepts covered

| Concept | Where |
|---|---|
| Exploratory Data Analysis | `eda.py` |
| Missing value imputation | `train.py` → `preprocess()` |
| Feature engineering | `train.py` → FamilySize, Title, FareLog |
| One-hot encoding | `train.py` → pd.get_dummies |
| Train/test split | `train.py` |
| Feature scaling (StandardScaler) | `train.py` |
| Logistic Regression | `train.py` |
| Accuracy, ROC-AUC, Confusion Matrix | `train.py` |
| Cross-validation | `train.py`, `compare_models.py` |
| Model comparison | `compare_models.py` |
| Feature importance | `compare_models.py` |
| Model persistence (joblib) | `train.py`, `predict.py` |

---

## Expected results

| Model | CV Accuracy |
|---|---|
| Logistic Regression | ~80–81% |
| Random Forest | ~82–83% |
| Gradient Boosting | ~82–84% |
| SVM | ~80–82% |

---

## Next steps to explore

- Tune hyperparameters with `GridSearchCV`
- Add `CalibratedClassifierCV` for better probability estimates
- Try `XGBoost` or `LightGBM` for higher accuracy
- Build a Flask/FastAPI REST endpoint around `predict.py`
- Submit predictions to the Kaggle competition
