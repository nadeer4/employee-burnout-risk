# Predicting Employee Burnout Risk: Auditing the Label Before Trusting the Model

How well do work hours, recovery (sleep, physical activity), access to mental-health support and work context predict an employee's burnout-risk category, and how much does self-reported stress add? This project answers that with ordinal and tree-based models. First, though, it asks a question most analyses skip: **where did the label come from?**

**Author:** Romaisa Nadeem · *Originally developed for a graduate course in business analytics.*

**Tools:** Python · pandas · scikit-learn · statsmodels · SciPy · matplotlib · seaborn

![Label audit](images/label_audit.png)

## Key findings

**1. The burnout label is a rule on stress, so no model can exceed about 73% accuracy.**
The dataset's publisher doesn't say how `Burnout_Risk` was assigned, so we audited it before modelling:
- Every employee with stress 1–3 is labelled Low, and every employee with stress 9–10 is labelled High.
- At stress 4–8 the labels look random. No variable predicts them (all p > .17), and a random forest using every variable does no better than guessing the most common class (41.5% vs. 41.2%).
- Hours and physical activity are spread perfectly evenly across their ranges, and almost no variables correlate with each other. Both are signs the data is **simulated**.

So the best any model can do is about **73.1% accuracy**. High scores here mostly mean a model has rediscovered the stress rule.

**2. Without stress, prediction is weak. Weekly hours are the only real signal.**

![Model accuracy](images/model_accuracy.png)

| Model (test set, 300 employees) | Accuracy | Macro-F1 | Quadratic weighted kappa | High-risk recall | High-risk called Low |
|---|---|---|---|---|---|
| Always guess the most common class | 40.7% | 0.19 | 0.00 | 0% | 100% |
| Random forest, **without** stress | 54.0% | 0.42 | 0.32 | 68% | 30.3% |
| Decision tree, **with** stress | 75.0% | 0.74 | 0.81 | 80% | **0.8%** |

- **Without stress:** in the ordinal logistic regression, each extra weekly hour raises the odds of a higher risk category by **9%** (odds ratio 1.09, 95% CI 1.08–1.10). Sleep, physical activity, support access, industry and work mode show no association.
- **With stress:** a 4-level decision tree rediscovers the stress rule and reaches the ceiling. Its 75% test accuracy is slightly above the 73.1% estimated on the full dataset, which is within normal variation for a 300-person test set.

![Hours and risk](images/hours_risk.png)

The high-risk share rises from 15.6% to 61.7% across working-hour bands, matching published research on long hours. However, hours correlate with stress (ρ = 0.51) and the label is built from stress, so this pattern doesn't independently confirm that research.

**3. A screening tool, with a fairness check.**
We proposed a quarterly early-warning screen for HR wellbeing staff that offers voluntary check-ins. The alert threshold was chosen on training data only, to catch at least 80% of High-risk employees. On the test set, the screen (ordinal logistic regression, with stress):
- flags **37%** of employees,
- catches **82%** of High-risk cases,
- is right **88%** of the time it raises an alert, **2.2×** better than random.

![Fairness by hours](images/fairness_hours.png)

The fairness audit found no meaningful gaps by gender, age or industry (all under 10 points). It did find a **27.5-point gap across working-hour bands**: the screen catches 92% of High-risk employees working 55+ hours but only 65% of those working 30–40 hours. Burnout from sources other than long hours would be missed, so the design keeps self-referral open to everyone and audits recall by hours band every quarter.

**4. Main lesson: better labels matter more than better algorithms.**
Before any real use, the model would need retraining on data labelled with a validated instrument such as the Maslach Burnout Inventory.

## Approach

| Stage | What was done |
|---|---|
| Problem framing | Question informed by a review of published research (a *critically appraised topic*) on work demands, recovery and support. Job satisfaction and stress were treated as too close to burnout to be fair predictors, so stress is only added in a second feature set. |
| Data audit | Data-quality checks, distribution-shape tests (Kolmogorov–Smirnov), correlation checks, label reconstruction with shallow trees, and a randomness test for the mixed stress band. |
| Feature sets | **A:** hours, sleep, physical activity, support access, industry, work mode. **B:** Set A plus stress. Gender and age were excluded as predictors and used only for the fairness audit. |
| Models | Majority and stratified baselines, ordinal logistic regression (proportional odds), multinomial logistic regression, decision tree, random forest. |
| Validation | Stratified 80/20 split; 5-fold stratified grid search on macro-F1 inside scikit-learn pipelines; one-standard-deviation rule favouring the simpler model; test set used once. |
| Evaluation | Accuracy, balanced accuracy, macro-F1, quadratic weighted kappa, ordinal MAE, ROC-AUC, High-risk recall and precision, and the **critical miss rate** (High-risk called Low). |
| Interpretation | Odds ratios with confidence intervals, joint Wald tests, proportional-odds check, permutation importance. |
| Deployment design | Screening threshold from out-of-fold predictions; fairness audit across gender, age, industry, work mode and hours; risk and mitigation plan including privacy (Ontario), stigma, drift and the risk of turning a workload problem into an individual one. |

## Limitations

- **The data appears simulated** and the label is unvalidated, so the results demonstrate the method, not facts about real employees.
- **Missing variables:** manager support and work–family conflict, two key factors in the research, aren't in the data.
- **Cross-sectional data:** every finding is an association, not a cause.
- **Narrow measures:** sleep is measured as duration only, and support as *access to a program*, not actual support.

## Repository structure

```
├── employee_burnout_risk.ipynb   # full analysis, with outputs
├── data/
│   └── mental_health_productivity_2026.csv   # 1,500 employees, 13 columns
├── images/                       # README charts
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/<your-username>/employee-burnout-risk.git
cd employee-burnout-risk
pip install -r requirements.txt
jupyter notebook employee_burnout_risk.ipynb   # run all cells (about 1 minute)
```

All randomness is fixed (`random_state=42`).

## Data

[Mental Health & Productivity 2026](https://www.kaggle.com/datasets/shadab80k/mental-health-productivity-2026) by shadab80k on Kaggle, included in `data/` with credit to the original publisher: 1,500 employee records, 13 variables, 10 countries and 6 industries. The publisher doesn't document how the data was collected or how the burnout label was assigned. Section 2.4 of the notebook investigates this.

## Author

Romaisa Nadeem
