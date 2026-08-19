# Fraud Mule Account Detection

An end-to-end, leakage-safe machine learning pipeline to identify mule bank accounts from anonymized transaction and demographic data — built for the **IIT Hyderabad × Bank of India** hackathon.

## Problem Statement

Mule accounts are real bank accounts used by fraudsters to receive, move, and hide stolen money. Account holders are either **complicit** (knowingly paid), **deceived** (job-scam victims), or **synthetic** (fake/stolen KYC). Given a real-world, highly imbalanced dataset, the goal is to build a classification system that flags high-risk accounts for investigation while keeping false alarms low.

## Dataset

- **9,082 accounts**, **3,923 anonymized features**
- **81 positive (mule) accounts — 0.89% base rate**, making this a severe class-imbalance problem
- Features spanned transaction blocks, demographics (residence type, occupation, gender, customer segment), and account metadata — decoded via exploratory data analysis and mule-rate distribution analysis

## Pipeline Overview

The solution is structured as a 6-step, leakage-safe pipeline:

### 1. Data Preprocessing & Leak Removal
- Dropped confirmed leakage columns (label proxy, month indicator) and shuffled rows to remove class ordering
- Screened every remaining feature with **rank-AUC** and **categorical purity tests**, exempting 18 bank-flagged features — flagged and dropped **7 leaking features**
- Cleaned data types, removed **359 zero-variance** and **640 exact-duplicate** columns

### 2. Redundancy Reduction & Feature Engineering
- Applied a **greedy rank-correlation filter** to collapse near-duplicate features into representative "families," reducing **3,923 → 2,077 features**
- Engineered 100+ label-free features: missingness profiles, family aggregates, log transforms, account-age, and pairwise interaction terms

### 3. Leak-Safe Cross-Validation
- **In-fold** median imputation and **smoothed target encoding** (6 categoricals) — fit only on training folds to prevent leakage
- Added **Isolation Forest** and **PCA reconstruction error** anomaly features to capture behavior missed by standard features
- **In-fold feature selection**: top-120 features by gain, stability-checked across folds, with 18 bank-flagged features force-kept

### 4. Class Imbalance Handling
Benchmarked four strategies via cross-validated AUC-PR bake-off:

| Method | AUC-PR |
|---|---|
| Class weighting | 0.844 |
| Focal reweighting | 0.009 |
| **SMOTE (winner)** | **0.864** |
| Balanced ensembling | 0.720 |

### 5. Modeling & Validation
- Trained a **rank-averaged ensemble of LightGBM + XGBoost + CatBoost**
- Validated with **5-fold repeated stratified CV** and **5×3 nested CV** (unbiased estimate at top-1% alert budget)
- Final model uses **137 selected features**

### 6. Calibration, Explainability & Deployment
- Calibrated raw scores using **isotonic regression** on out-of-fold predictions
- Generated **SHAP values** and gain-based feature importance, with anomaly-based reason codes per flagged account for investigator triage
- Output: risk-scored `flagged_accounts.csv` with tracked precision/recall

## Results

| Metric | Value |
|---|---|
| Ensemble CV AUC-PR (5-fold × 3 repeats) | **0.880 ± 0.004** |
| Ensemble CV ROC-AUC | **0.982 ± 0.004** |
| Nested (unbiased) AUC-PR @ top-1% budget | **0.849** |
| Nested (unbiased) precision / recall @ top-1% | **70.5% / 77.8%** |
| Deployment flagging (91 accounts ≈ top 1%) | Precision **76.9%**, Recall **86.4%**, F1 **0.814** — caught **70 of 81** mule accounts, 21 false alarms |

## Planned Improvements (Next Round)

The team identified network- and behavior-level features to push performance further:
- **Velocity features** — time between credit and next debit, % withdrawn quickly
- **Pass-through features** — debit/credit ratio, net retention ratio
- **Transaction pattern features** — hourly/daily patterns, night/weekend ratios
- **Network degree & fan-in/fan-out features** — incoming/outgoing connections, many-to-one and one-to-many transfer patterns
- **Economic profile deviation features** — transactions inconsistent with declared age, occupation, or account type

> *"The crime is not in the individual account. The crime is in the network."*

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `LightGBM` · `XGBoost` · `CatBoost` · `imbalanced-learn (SMOTE)` · `SHAP` · `Matplotlib` · `NetworkX` · `Joblib`

## Repository Contents

```
├── mule_fraud_detection_compiled.ipynb   # Full pipeline notebook
├── mule_model_bundle.joblib              # Trained model bundle (ensemble + calibrator + metadata)
├── flagged_accounts.csv                  # Risk-scored account output
├── scoring_meta.json                     # Deployment scoring metadata
└── README.md
```

## Team

Ayansh Shankar · Peeyush Agarwal (IIT Kanpur) · Kartik Bisht · Sneha (IIT Guwahati)

---
*Built as part of the IIT Hyderabad × Bank of India Fraud Detection Hackathon.*
