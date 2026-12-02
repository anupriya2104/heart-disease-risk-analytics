# Results

## Population analytics (319,795 respondents, 8.56% prevalence)
- Each decade of age multiplies the odds of heart disease by **1.68** (adjusted).
- Strongest adjusted factor: **Stroke** (OR 2.84).
- **Confounding:** stroke's crude OR 7.08 → 2.84 adjusted; difficulty walking 4.34 → 1.22. Much of the raw association is age.
- Prevalence rises from 3.3% with no major conditions to 38.1% with 3+ (**11.7×**).

## Model comparison (3-fold stratified CV, 255,836 rows)
| Model | ROC-AUC | PR-AUC | Brier | Recall @ 0.5 |
|---|---|---|---|---|
| Logistic regression (balanced) | 0.841 | 0.347 | 0.1668 | 77% |
| Random forest (balanced) | 0.840 | 0.345 | 0.1584 | 79% |
| LightGBM (no weighting) | 0.842 | 0.346 | 0.0655 | 9% |
| LightGBM (class weights) | 0.841 | 0.348 | 0.1646 | 80% |
| LightGBM + SMOTE | 0.804 | 0.256 | 0.0858 | 28% |

Reweighting and SMOTE do not improve ranking (SMOTE vs plain LightGBM AUC Δ = -0.0381); they only shift
probabilities. So the final model is **plain LightGBM + isotonic calibration**, with recall handled by the threshold.

## Final model on the untouched test set (63,959 rows)
- ROC-AUC **0.8419** (logistic regression 0.8399), PR-AUC **0.336** (3.9× random)
- Calibration: Brier 0.0658 calibrated vs 0.164 class-weighted; mean predicted risk 8.5% vs 34.0% (true 8.6%)
- Default 0.5 threshold catches only **6%** of cases → screening threshold **0.089** chosen on validation:
  recall **81%**, precision 22%, specificity 73%, flags 31% of people
- Logistic regression ranks almost as well (AUC gap +0.002): risk here is close to additive. LightGBM is kept for its calibrated probabilities and captured interactions, not for raw AUC
- Top 10% highest-risk capture **42%** of cases; top 20% capture **64%**

| Risk tier | % of people | % of cases | Observed rate | Mean predicted |
|---|---|---|---|---|
| Low | 57% | 11% | 1.6% | 1.6% |
| Moderate | 23% | 26% | 9.6% | 9.3% |
| High | 13% | 33% | 21.4% | 21.1% |
| Very high | 6% | 30% | 40.6% | 41.1% |

Top SHAP drivers: age, gen_health, male, smoking, diabetes_yes, stroke.

Fairness (recall at the threshold): sex {'Female': 0.73, 'Male': 0.862}, age {'18-44': 0.256, '45-64': 0.664, '65+': 0.905}, race groups (n ≥ 500)
72%–87%. Race is excluded from the features and used only for this audit.
**Finding:** one global threshold gives only 26% recall for 18–44s, because their base rate is low. Recommended
fix: age-band-specific thresholds (or a separate young-adult programme), evaluated with the same audit.

## Resume bullets (auto-generated from the numbers above)
- Analysed **320K CDC BRFSS survey records** with SQL cohort analysis and adjusted logistic regression; quantified risk drivers (OR 1.68 per decade of age, stroke OR 2.84) and showed how age confounding inflates crude associations.
- Compared logistic regression, random forest and LightGBM with class weighting and SMOTE under stratified CV; selected a **calibrated LightGBM (ROC-AUC 0.84, PR-AUC 0.34, Brier 0.066 vs 0.164 class-weighted)** after finding SMOTE and reweighting distorted probabilities without improving ranking.
- Tuned the decision threshold for screening: **81% recall** vs 6% at the default; top 20% of risk scores captured 64% of cases.
- Built risk tiers (top tier: 41% observed rate, 30% of cases from 6% of people), SHAP explanations and a fairness audit across sex, age and race that surfaced a young-adult recall gap; deployed a Streamlit risk calculator with per-person driver explanations.
