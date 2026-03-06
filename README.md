# QoS Prediction in 5G RAN using Machine Learning

> **Course:** 602 — Principles of Data Science  
> **Author:** Sri Ramm Sekar Sasirekha (UID: 121949820)  
> **Notebook:** `602.p5.SriRammSekarSasirekha.ipynb`

---

## Overview

This project builds a complete end-to-end machine learning pipeline to predict **downlink throughput (Quality of Service)** in a **5G Radio Access Network (RAN)**. It uses real-world drive-test measurements collected in the Berlin V2X vehicular scenario and progresses through five structured phases — from raw data collection all the way to a high-accuracy ensemble model.

**Best Result: Voting Regressor (XGBoost + LightGBM + Random Forest) → R² = 0.96**

---

## Research Question

> *Can we use 5G radio, mobility, and context features to predict the **downlink throughput** of a vehicular UE under Carrier Aggregation (CA)?*

**Hypothesis (H1):** If radio link quality and allocated resources improve (higher `PCell_SNR`, `RSRP`, `Downlink_Num_RBs`), then the downlink data rate (`target`) will increase significantly.

---

## Dataset

| Property | Details |
|---|---|
| **Source** | Kaggle — [QoS Prediction Challenge (AI/ML in 5G)](https://www.kaggle.com/) |
| **Origin** | Berlin V2X drive-test measurements |
| **Split** | `Train.csv` + `Test.csv` + `VariableDefinitions.csv` |
| **Target** | `target` — Downlink data rate in **bits per second** (continuous regression) |

### Key Feature Groups
- **Radio Signal Metrics** — RSRP, RSRQ, RSSI, SNR for PCell & SCell (continuous)
- **Resource Allocation** — Downlink Number of Resource Blocks (`Num_RBs`), Bandwidth (MHz)
- **Mobility & GPS** — Latitude, Longitude, Altitude, Speed
- **Context / Environment** — Area type (Residential, Commercial, etc.), Cell Identity
- **Weather** — Temperature, Humidity, Wind Speed, Precipitation (weak predictors)
- **Temporal Features** — Hour encoded as `hour_sin` / `hour_cos` (diurnal pattern)

---

## Project Structure — 5 Phases

### Phase 1 — Data Collection
- Loaded training and test datasets from Google Drive
- Explored dataset shape, data types, and variable definitions
- Understood the population: drive-test observations from a metropolitan vehicular network

### Phase 2 — Data Cleaning & Preprocessing
- **Duplicate check** — 0 duplicates found
- **Missing value analysis** — Identified null patterns across signal and context columns
- **Imputation strategy:**
  - Domain-driven formulas (bandwidth → RB count derivation)
  - Cell-ID-grouped median imputation for radio metrics
  - KNN Imputer for residual nulls
- **Outlier detection** — Box plots + Z-score (threshold = 3); values clipped to 3GPP standard bounds since extreme telecom values carry real signal

### Phase 3 — Exploratory Data Analysis (EDA)
- Descriptive statistics across train/test splits
- Distribution plots saved for all numeric & categorical features
- **Correlation heatmaps** — Strong positive block: SNR, RSRP, RSRQ, RSSI, Num_RBs → `target`
- **Mutual information & chi-squared** — Radio metrics dominate; weather features are near-zero
- **Simpson's Paradox** — Identified cases where area-level aggregation reverses within-group trends
- **Seasonality** — Clear diurnal pattern in mean target via `hour_sin / hour_cos`

### Phase 4 — Feature Engineering & Selection
- Feature engineering pipeline: signal ratios, clipped radio bounds, temporal cyclical encoding
- **Dimensionality reduction comparison:**
  - **PCA** — Highest reduction; retained 95% variance in far fewer components
  - **LassoCV** — Eliminated near-zero-coefficient weather features
- Three dataset variants: Full Features, PCA-reduced, LassoCV-selected
- Full Features selected as final training set (maximum information)

### Phase 5 — Model Training, Evaluation & Improvement

#### Models Trained
| Model | Dataset | R² Score |
|---|---|---|
| Ridge Regression | Full Features | Lower baseline |
| SVR | Full Features | Moderate |
| Decision Tree | Full Features | Moderate |
| **XGBoost** | **Full Features** | **~0.935** |
| **Voting Regressor** (XGB + LGB + RF) | **Full Features** | **~0.960** ✅ |

#### Evaluation Metrics
- **R²** (primary) — proportion of variance explained
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **Learning curves** — Used to diagnose overfitting / underfitting

#### Key Findings
- XGBoost alone achieves R² ≈ 0.935; the ensemble pushes it to **R² ≈ 0.96**
- No significant overfitting observed — training and validation scores converge well
- Radio signal quality (SINR, RSRP) and resource blocks (Num_RBs) are the dominant predictors
- Weather features showed minimal predictive power (confirmed by mutual information and LassoCV)

---

## Conclusions

1. **Hypothesis confirmed** — Higher SINR, RSRP, and allocated RBs strongly predict higher downlink throughput
2. **Best model** — Voting Regressor (XGBoost + LightGBM + Random Forest) with R² = 0.96
3. **Feature insight** — Radio metrics + resource allocation account for most variance; context and weather play minor roles
4. **Practical implication** — A lightweight ML model can predict 5G QoS in real-time using standard drive-test features, enabling proactive network optimization

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| Pandas, NumPy | Data wrangling |
| Scikit-learn | ML models, PCA, LassoCV, GridSearchCV |
| XGBoost | Gradient boosted trees |
| LightGBM | Fast gradient boosting |
| Matplotlib, Seaborn | Visualization |
| SciPy | Z-score outlier detection |
| Google Colab (T4 GPU) | Execution environment |

---

## How to Run

1. Open the notebook in **Google Colab** (GPU recommended — T4 or higher)
2. Mount Google Drive and update `BASE` path to point to your dataset folder containing `Train.csv`, `Test.csv`, and `VariableDefinitions.csv`
3. Run cells sequentially from Phase 1 through Phase 5

```python
BASE = "/content/drive/MyDrive/602_Project_SriRamm_Sekar_Sasirekha_121949820"
```

---

## Repository Contents

```
5GQoS-Analysis/
├── 602.p5.SriRammSekarSasirekha.ipynb   # Full 5-phase project notebook
└── README.md                             # This file
```
