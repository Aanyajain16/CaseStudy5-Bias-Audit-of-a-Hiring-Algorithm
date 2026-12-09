# Bias Audit of a Hiring Algorithm

Auditing a hiring classifier for demographic disparities using **IBM AI Fairness 360 (AIF360)** and **SHAP**.

This project audits a machine-learning model that predicts hiring decisions. It measures whether the model treats groups differently, applies two bias-mitigation techniques, and uses SHAP to explain individual decisions in plain language for non-technical stakeholders.

## Objectives

1. Examine a hiring classifier for demographic disparities.
2. Measure **demographic parity** and **equalized odds**.
3. Reduce bias with **Reweighing** (pre-processing) and **Equalized Odds Post-processing**.
4. Explain individual decisions with **SHAP**.

## Repository contents

| File | Description |
|---|---|
| `Hiring_Algorithm_Bias_Audit_Unit5.ipynb` | Main notebook with the full audit |
| `data.csv` | Hiring dataset (1,500 applicants) |
| `README.md` | Project overview |

## Dataset

1,500 applicants and 11 columns, with no missing values or duplicates.

| Column | Description |
|---|---|
| `Age` | Applicant age (20-50) |
| `Gender` | Protected attribute (0 / 1) |
| `EducationLevel` | Education level (1-4) |
| `ExperienceYears` | Years of experience (0-15) |
| `PreviousCompanies` | Number of previous employers (1-5) |
| `DistanceFromCompany` | Distance from home to company |
| `InterviewScore` | Interview score (0-100) |
| `SkillScore` | Skill test score (0-100) |
| `PersonalityScore` | Personality test score (0-100) |
| `RecruitmentStrategy` | Recruitment channel (1, 2 or 3) |
| `HiringDecision` | **Target:** 1 = hired, 0 = not hired (about 31% hired) |

## Methodology

1. **Load and clean** the data, then compare hiring rates across groups.
2. **Split** into train (60%), validation (20%) and test (20%).
3. **Convert** to AIF360 datasets, defining the privileged and unprivileged groups.
4. **Measure bias in the data** with Statistical Parity Difference and Disparate Impact.
5. **Train a baseline** Logistic Regression model.
6. **Measure model fairness** with Equal Opportunity Difference and Average Odds Difference, plus per-group TPR and FPR.
7. **Apply Reweighing** to the training data, then retrain.
8. **Apply Equalized Odds Post-processing**, fit on the validation set and evaluated on the test set.
9. **Compare** baseline, Reweighing and post-processing on fairness and accuracy.
10. **Explain with SHAP** using global importance plots and a waterfall plot for a single applicant.

## Fairness metrics used

| Metric | Measures | Ideal value |
|---|---|---|
| Statistical Parity Difference | Gap in hiring rates between groups (demographic parity) | 0 |
| Disparate Impact | Ratio of hiring rates between groups | 1 (below 0.8 is flagged by the four-fifths rule) |
| Equal Opportunity Difference | Gap in true positive rates (equalized odds) | 0 |
| Average Odds Difference | Average gap in TPR and FPR (equalized odds) | 0 |

## Key findings from the dataset

- Hiring rates by gender are almost identical: **31.1% vs 30.9%**, so the data shows essentially no gender disparity.
- **`RecruitmentStrategy` is the strongest driver of hiring**: strategy 1 has a 71.7% hiring rate versus about 14% for strategies 2 and 3, even though skill and interview scores are similar across strategies.
- Education level, skill score, personality score and interview score have modest positive effects. Age, gender and distance have almost none.
- Because the baseline disparity is very small, the mitigation techniques have little to correct. This is itself a valid audit result.

## How to run

```bash
pip install aif360 shap scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook Hiring_Algorithm_Bias_Audit_Unit5.ipynb
```

Place `data.csv` in the same folder as the notebook, then run the cells from top to bottom.

## Tech stack

Python, pandas, NumPy, scikit-learn, IBM AI Fairness 360, SHAP, Matplotlib

## Notes

- The meaning of the `Gender` codes (0 / 1) and `EducationLevel` values should be confirmed against the original data source.
- Fairness mitigation often trades a little accuracy for fairness, and improving demographic parity can slightly worsen equalized odds, and the reverse. Which one to prioritise is a policy decision, not only a modelling one.

## References

- Bellamy et al., *AI Fairness 360: An extensible toolkit for detecting and mitigating algorithmic bias* (IBM, 2018)
- Kamiran & Calders, *Data preprocessing techniques for classification without discrimination* (2012)
- Hardt, Price & Srebro, *Equality of Opportunity in Supervised Learning* (2016)
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP, 2017)
