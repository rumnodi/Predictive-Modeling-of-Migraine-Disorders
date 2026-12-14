# Migraine Type Classification

Multi-class classification of migraine subtypes from patient symptoms, using classical machine learning models and SMOTE to handle severe class imbalance.

## Overview

Different migraine types call for different treatment, but telling them apart from symptoms alone is not trivial. This project trains and compares six classifiers that predict a patient's migraine type from 23 clinical features such as headache duration, frequency, intensity, nausea, visual and sensory symptoms, vertigo and more.

## Dataset

- **Size:** 400 patients, 24 columns (23 features + target)
- **Missing values:** none
- **Target (`Type`), 7 classes:**

| Label | Migraine type |
|---|---|
| 0 | Basilar-type aura |
| 1 | Familial hemiplegic migraine |
| 2 | Migraine without aura |
| 3 | Other |
| 4 | Sporadic hemiplegic migraine |
| 5 | Typical aura with migraine |
| 6 | Typical aura without migraine |

- **Features:** `Age`, `Duration`, `Frequency`, `Location`, `Character`, `Intensity`, `Nausea`, `Vomit`, `Phonophobia`, `Photophobia`, `Visual`, `Sensory`, `Dysphasia`, `Dysarthria`, `Vertigo`, `Tinnitus`, `Hypoacusis`, `Diplopia`, `Defect`, `Ataxia`, `Conscience`, `Paresthesia`, `DPF`
- **Class imbalance:** heavily skewed. "Typical aura with migraine" makes up about 77% of the training split (247 of 320), while the rarest classes have only 14 to 18 training samples.

## Approach

1. **Exploration:** checked shape, types, nunique, duplicates and the target distribution.
2. **Encoding:** `LabelEncoder` on the target.
3. **Scaling:** `StandardScaler` on all features.
4. **Split:** 80/20 train/test (`random_state=42`).
5. **Imbalance handling:** **SMOTE** applied to the training set only, growing it from 320 to 1,386 rows (198 per class). The test set is left untouched.
6. **Modeling:** six classifiers trained on the resampled data and evaluated on the original, imbalanced test set (80 samples).
7. **Evaluation:** accuracy, macro F1, per-class precision/recall, and confusion matrices.

## Models

- Random Forest (`class_weight='balanced'`)
- Logistic Regression (multinomial)
- Decision Tree
- AdaBoost (500 estimators)
- Gradient Boosting
- XGBoost

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| **XGBoost** | **0.950** | 0.85 |
| Random Forest | 0.938 | 0.82 |
| Gradient Boosting | 0.938 | **0.86** |
| Decision Tree | 0.888 | 0.75 |
| Logistic Regression | 0.863 | 0.81 |
| AdaBoost | 0.863 | 0.70 |

**Takeaways**

- Tree-based ensembles (XGBoost, Gradient Boosting, Random Forest) clearly outperform the single decision tree, AdaBoost and logistic regression.
- XGBoost has the best accuracy; Gradient Boosting has the best macro F1, meaning it treats the rare classes best overall.
- The hardest class is **Sporadic hemiplegic migraine** (only 2 test samples), which is often confused with the majority class. Basilar-type aura is the next most commonly confused.

## Limitations

- The test set is only 80 samples, and several classes have 2 to 6 examples, so per-class scores are noisy. A few predictions change the numbers a lot. Stratified k-fold cross-validation would give a more reliable estimate.
- `StandardScaler` is fit on the full dataset before the train/test split, which causes minor data leakage. Fitting it on the training set only (for example inside a pipeline) is cleaner.
- Hyperparameters are mostly defaults; no tuning was done.

## Getting Started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
jupyter notebook Migraine_Classification.ipynb
```

The notebook currently reads the CSV from Google Drive. To run it locally, replace that path with your local copy, e.g. `df = pd.read_csv("data/migraine.csv")`.

## Project Structure

```
├── Migraine_Classification.ipynb   # full analysis and modeling
├── data/                           # dataset (add here)
└── README.md
```

## Possible Improvements

- Stratified cross-validation and hyperparameter tuning (`GridSearchCV` / `Optuna`)
- Scaler fit inside an `imblearn` pipeline to avoid leakage
- Feature importance / SHAP analysis for clinical interpretability
- Class-weighted loss as an alternative to SMOTE

## Disclaimer

This is an educational project and is **not** a medical diagnostic tool.
