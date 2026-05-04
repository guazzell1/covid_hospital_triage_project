# COVID-19 Hospital Triage — Predictive Modeling & Analysis

Capstone project for **HarvardX CS109x: Introduction to Data Science with Python**.

The goal is to predict whether a COVID-19 patient requires urgent hospitalization
(within 1 day of symptom onset) based on demographic data and reported symptoms.

---

## Overview

This project covers the full data science pipeline applied to a real-world medical
triage problem:

1. **Data Pre-Processing** — missing value detection and kNN imputation
2. **EDA** — exploratory analysis of age groups, symptom distributions, and class patterns
3. **Classification** — kNN and Logistic Regression models
4. **Evaluation** — accuracy, recall, precision, specificity, and F1-score
5. **ROC & AUC Analysis** — threshold selection under different deployment constraints

---

## Dataset

Patient records collected during a COVID-19 peak wave.

| Feature | Description |
|---|---|
| `age` | Patient age |
| `sex` | Patient sex |
| `cough`, `fever`, `chills` | Binary symptom flags (1 = present, 0 = absent) |
| `sore_throat`, `headache`, `fatigue` | Binary symptom flags (1 = present, 0 = absent) |
| `Urgency` | Target variable — 1 if admitted within 1 day, 0 otherwise |

---

## Key Results

- Fever and fatigue were the most prevalent symptoms among urgent cases
- The 40–50 age group showed the highest urgency frequency
- Accuracy alone proved insufficient due to class imbalance — ROC/AUC analysis
  was used to select the optimal model threshold per deployment scenario

---

## Stack

- Python, Pandas, NumPy
- scikit-learn (KNNImputer, KNeighborsClassifier, LogisticRegression)
- Matplotlib

---

## Structure

- `covid_hospital_triage.ipynb` — Main analysis notebook
- `covid.csv` — Raw dataset
- `covid_train.csv` — Train split (70%)
- `covid_test.csv` — Test split (30%)

---

## Course

[HarvardX CS109x — Introduction to Data Science with Python](https://www.edx.org/learn/data-science/harvard-university-introduction-to-data-science-with-python)
