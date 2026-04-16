# MEN2 Predictor: Full Project Documentation

## 1. Executive Summary
**MEN2 Predictor** is a reproducible machine learning pipeline designed to predict the risk of Medullary Thyroid Carcinoma (MTC) in patients with Multiple Endocrine Neoplasia type 2 (MEN2). By leveraging routine clinical features and accessible blood biomarkers (Calcitonin, CEA), the project provides a cost-effective alternative/precursor to expensive genetic sequencing for risk stratification. 

The project evaluates 5 machine learning paradigms across both pure clinical data and synthetically expanded datasets, establishing **XGBoost** as a "zero-miss" screening tool (100% sensitivity) and **LightGBM** as a high-accuracy triage tool (96.19% accuracy).

---

## 2. Clinical Problem & Motivation (The "20k Rs Question")
MEN2 is a rare hereditary cancer syndrome caused by *RET* gene mutations. The standard of care for diagnosing MEN2 and determining the necessity of prophylactic thyroidectomy is genetic testing.

* **The Barrier:** In developing countries like India, genetic testing costs approximately INR 19,000–20,000 (~$225 USD). 
* **The Consequence:** This cost is prohibitive for many families, leading to delayed diagnoses and missed opportunities for life-saving early interventions.
* **The Solution:** A machine learning model that uses inexpensive, routine biochemical tests and clinical presentations to accurately predict MTC risk, democratizing access to MEN2 triage.

---

## 3. Dataset & Curation
Because MEN2 is a rare disease, large standardized datasets do not exist. Data was meticulously aggregated from published biomedical literature.

* **Original Cohort:** 149 confirmed *RET* carriers.
* **Sources:** 10 peer-reviewed case reports and family cohorts (e.g., *Thyroid*, *Eur. J. Endocrinol.*).
* **Genetics:** Covers 14 distinct *RET* variants (e.g., K666N, C634Y), spanning all American Thyroid Association (ATA) risk categories (Moderate, High, Highest).
* **Clinical Features:**
  * Demographics (Age, Gender)
  * Biomarkers (Calcitonin numeric level, CEA numeric level, elevation flags)
  * Clinical Presentation (Thyroid nodules severity, Pheochromocytoma, Hyperparathyroidism)
  * Family history of MTC.

---

## 4. Technical Architecture & Methodology

The pipeline was built using Python (Scikit-Learn, Pandas, XGBoost, LightGBM, Imbalanced-Learn) and follows a rigorous 6-step rare-disease ML methodology:

1. **Retrospective Data Curation:** Extracting and parsing heterogeneous case studies into structured JSON formats.
2. **Data Preprocessing & Biomarker Imputation:** Handling missing values for the CEA biomarker using **MICE+PMM** (Multiple Imputation by Chained Equations with Predictive Mean Matching), anchored by 12 true observed pairs in the literature to ensure biological plausibility.
3. **Feature Engineering:** Creating derived features to capture clinical intuition (e.g., `age_squared`, `nodule_severity` [presence × multiple], and `risk_calcitonin_interaction`).
4. **Synthetic Data Expansion:** Generating an **Expanded Dataset (1,047 rows)** using variant-matched synthetic controls from literature distributions, coupled with **SMOTE** applied strictly to the training folds to balance positive/negative cancer cases.
5. **Stratified Model Training:** Utilizing an 80/20 Stratified Train/Test Split with Cross-Validation across 5 different model paradigms to ensure generalizability.
6. **Clinical Evaluation:** Prioritizing **Recall (Sensitivity)** for safe medical screening, backed by automated **95% Bootstrap Confidence Intervals** (1,000 iterations) to quantify statistical uncertainty on the small test sets.

---

## 5. Machine Learning Models
The pipeline evaluates 5 fundamentally different learning paradigms to ensure results are architecture-agnostic:
1. **Logistic Regression** (Baseline linear model, high interpretability)
2. **Random Forest** (Tree bagging and voting)
3. **Support Vector Machine** (Kernel-based maximum margin classification)
4. **XGBoost** (Gradient boosting with L1/L2 regularization)
5. **LightGBM** (Efficient leaf-wise gradient boosting)

---

## 6. Key Results & Clinical Application

The pipeline yields two distinct clinical tools tailored to different stages of patient care:

### A. The Screening Tool (Zero-Miss safety)
In primary screening, missing a cancer diagnosis (False Negative) is unacceptable.
* **Recommended Model:** XGBoost trained on the **Original (Paper-only) Dataset**.
* **Performance:** 
  * **Recall (Sensitivity): 100%** (Missed 0 MTC cases).
  * **Accuracy:** 83.33%.
* **Application:** First-line evaluation to safely rule out low-risk patients.

### B. The Triage Tool (High Accuracy discrimination)
In secondary triage, overall accuracy and precision are prioritized to limit false alarms.
* **Recommended Model:** LightGBM trained on the **Expanded Dataset**.
* **Performance:** 
  * **Accuracy: 96.19%**
  * **Precision:** 93.88%
  * **ROC AUC:** 0.9908
* **Application:** High-confidence risk stratification for surgical prioritization.

---

## 7. Explainability & Validation
To ensure the models are learning real biology and not "cheating" by memorizing genetic labels, the project implemented:
* **Ablation Studies:** Systematically removing feature groups (e.g., removing ATA risk levels, or removing Calcitonin entirely) to prove that the biochemical markers provide independent, high-value predictive power.
* **SHAP & LIME:** Integrated Shapley Additive Explanations (SHAP) to visualize the exact importance of each feature for both global model behavior and local, individual patient predictions.

---

## 8. Setup & Usage Instructions

### Environment Setup
```bash
git clone https://github.com/ArjunCodess/men2-predictor.git
cd men2-predictor
python -m venv venv
source venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

### Running the Pipeline
Run the orchestrator script to handle data creation, expansion, training, and testing:
```bash
# Evaluate XGBoost on original data (Screening-safe)
python main.py --m=xgboost --d=original

# Evaluate LightGBM on expanded data (High-accuracy)
python main.py --m=lightgbm --d=expanded

# Run the comprehensive benchmark (All models, Both datasets, triggers statistical significance tests)
python main.py --m=all --d=both

# Run feature Ablation Study
python main.py --ablation --m=lightgbm --d=expanded
```

### Making Predictions for New Patients
Use the clinical command-line tool to risk-stratify a new patient interactively:
```bash
python predict_cli.py
```
*(The CLI automatically prompts for patient age, gender, biomarkers, and symptoms, handles internal feature engineering, and provides a probability % and clinical verdict).*

---

## 9. Future Work
* **Immediate:** Deployment of a Clinical Decision Support Web Interface.
* **Short-Term:** Prospective validation via partnerships with local endocrinology clinics.
* **Long-Term:** Multi-center data collection to increase the raw cohort size beyond 150 patients, reducing reliance on synthetic data.