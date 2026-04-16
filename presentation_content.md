# MEN2 Predictor: Project Documentation for Presentation

This document contains a structured, comprehensive overview of the **MEN2 Predictor** project. It is organized into logical sections that can be directly mapped to slides for a PowerPoint presentation.

---

## Slide 1: Title Slide
* **Title:** MEN2 Predictor: Rare Disease Machine Learning Pipeline
* **Subtitle:** Predicting MEN2-Associated Medullary Thyroid Carcinoma in RET Carriers using Routine Biomarkers
* **Authors:** Arjun Vijay Prakash, Harnoor Kaur, Shashwat Mishra 
* **Key Achievements:** 
  * Accuracy: 96.19% 
  * Screening Recall: 100% 
  * Bronze Prize Winner at INSEF Regional Fair (Online) 2025-26

---

## Slide 2: The Problem - "The 20k Rs Question"
* **The Disease:** Multiple Endocrine Neoplasia type 2 (MEN2) is a rare hereditary cancer syndrome caused by RET gene mutations, leading to Medullary Thyroid Carcinoma (MTC).
* **The Barrier:** Confirmatory genetic testing for RET mutations is expensive. In India, it costs approximately INR 19,000–20,000 (~$225 USD).
* **The Consequence:** This cost is a prohibitive barrier for many families in resource-limited settings, preventing access to life-saving early diagnosis and intervention.
* **The Research Question:** Can we predict MTC risk using only routine, inexpensive blood tests (Calcitonin, CEA) and clinical features (without relying on expensive genetic sequencing)?

---

## Slide 3: Project Goal & Positioning
* **Objective:** Develop a reproducible machine learning workflow for screening-oriented risk stratification.
* **Positioning:** The tool is designed as a **screening and triage aid** to complement, not replace, confirmatory genetic testing.
* **Intended Use:** 
  * Serve as a triage mechanism to identify high-risk patients.
  * Prioritize patients who critically need genetic referral.
  * Ensure efficient allocation of limited healthcare resources in developing nations.

---

## Slide 4: Data Curation & Demographics
* **Challenge:** Rare diseases lack large, standardized ML datasets.
* **Solution:** Patient-level data was meticulously curated from 10 peer-reviewed case reports and cohorts.
* **The Cohort:** 
  * **149 confirmed real-world patients** (RET carriers).
  * Represents **14 distinct RET variants** (e.g., K666N, C634Y, S891A).
  * Covers all American Thyroid Association (ATA) risk categories (Moderate, High, Highest).
  * Age range: 0.17 - 90 years.
  * Target Variable: MTC Diagnosis (73 MTC cases observed).

---

## Slide 5: Features & Methodology
* **Clinical Inputs Used:**
  * Demographics: Age, Gender.
  * Clinical Presentation: Thyroid nodules (presence and severity), family history of MTC.
  * Biomarkers: Calcitonin levels, CEA levels.
  * Genetics (if known): RET variant, ATA clinical risk level.
* **Handling Incomplete Data:** 
  * Used Multiple Imputation by Chained Equations with Predictive Mean Matching (MICE+PMM) to impute missing CEA values. 
  * Based on 12 true observed pairs in the literature, preserving biological plausibility.

---

## Slide 6: Dataset Strategies
To handle the challenges of small sample sizes and class imbalance, the project evaluates models on two distinct data paradigms:
1. **Original Dataset (n = 149):** 
   * Strict, paper-only clinical cohort.
   * Real patient data.
2. **Expanded Dataset (n = 1,047):** 
   * The original cohort augmented with variant-matched synthetic controls.
   * Trained with SMOTE (Synthetic Minority Over-sampling Technique) to balance cancer vs. non-cancer classes.

---

## Slide 7: Machine Learning Pipeline
* **Algorithms Benchmarked:** Evaluated 5 fundamental ML paradigms to ensure results generalize:
  1. Logistic Regression (Baseline linear model).
  2. Random Forest (Tree bagging / voting).
  3. Support Vector Machine (Kernel-based mapping).
  4. XGBoost (Gradient boosting).
  5. LightGBM (Efficient leaf-wise gradient boosting).
* **Validation:** 
  * 80/20 stratified train/test split.
  * Rigorous uncertainty quantification using 95% bootstrap confidence intervals (1,000 iterations).

---

## Slide 8: Results - The Screening Tool (Zero-Miss)
* **Goal:** In early medical screening, *Sensitivity (Recall)* is the most critical metric. Missing a cancer case is unacceptable.
* **Best Model:** **XGBoost on the Original Dataset**.
* **Performance:**
  * **Recall:** **100%** (0 out of 15 cancers missed in the hold-out test set).
  * **Accuracy:** 83.33%.
* **Conclusion:** Proves that a "zero-miss" screening is biologically and computationally possible using just routine biomarkers and clinical presentation.

---

## Slide 9: Results - The Triage Tool (High Accuracy)
* **Goal:** High accuracy and precision to discriminate risk levels and limit false positives during follow-up triage.
* **Best Model:** **LightGBM on the Expanded Dataset**.
* **Performance:**
  * **Accuracy:** **96.19%**
  * **Recall:** 90.20%
  * **Precision:** 93.88%
  * **ROC AUC:** 0.9908
* **Conclusion:** Synthetic data expansion significantly improves overall discrimination capability for the LightGBM architecture.

---

## Slide 10: Extensibility & Clinical Implementation
* **Ablation Studies:** Proved the models aren't "cheating". The models rely heavily on biochemical features (Calcitonin/CEA) and don't just memorize the genetic ATA risk levels.
* **Clinical Pipeline Interface:** Developed a dynamic Command Line Interface (CLI) where physicians can input patient data (age, biomarkers, nodules) and instantly receive a percentage probability and risk verdict algorithmically.
* **Explainability:** Integrated SHAP and LIME algorithms so doctors can see *why* the model made a specific prediction for a specific patient.

---

## Slide 11: Summary & Future Work
* **Scientific Contribution:** Provided a reproducible rare-disease benchmark highlighting how synthetic augmentation changes ML behavior in safety-critical medical contexts.
* **Immediate Value:** Offers a free, algorithmic alternative to stratify risk for families who cannot afford the $225 genetic test in India.
* **Future Roadmap:**
  * Prospective validation in partnership with endocrinology clinics.
  * External multi-center validation cohorts.
  * UI/UX deployment as a web or mobile clinical decision support tool.

---

*End of Presentation Content*
