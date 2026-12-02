# Model choice, class imbalance and evaluation metrics — justification

*Text prepared for the report. Numbers are the held-out test set (n = 2,581) unless stated. Every
figure here is reproduced by `scripts/train.py` and the notebook, and stored under `outputs/tables/`.*

## 1. Why these four models

The four classifiers were chosen to span a deliberate range of complexity and assumptions, so that
the comparison itself is informative rather than a contest between near-identical models:

| Model | Family | What it adds to the comparison |
|---|---|---|
| **Logistic Regression** (elastic-net) | Linear, parametric | A transparent, well-calibrated baseline whose coefficients are directly interpretable as log-odds / odds ratios. Hard to overfit. |
| **Decision Tree** | Non-linear, rule-based | Captures interactions and non-monotone effects with human-readable rules; a single tree is high-variance, which tests how much structure the data really support. |
| **Random Forest** | Bagging ensemble | Reduces the variance of a single tree by averaging many; tests whether non-linear structure beyond a single tree helps. |
| **Gradient Boosting** (histogram) | Boosting ensemble | Usually the strongest model for tabular data; included as the "ceiling" to test whether added complexity buys accuracy. |

The logic is a *complexity ladder*: a linear model, a single non-linear model, and two ensembles
(one that reduces variance, one that reduces bias). If the ensembles clearly beat the linear model,
the relationships are strongly non-linear; if they do not, a simple model is sufficient and should be
preferred for interpretability. A no-skill **dummy** classifier (predicts the base rate) is included
as the floor every model must beat.

**What the comparison shows.** On ranking quality the three strongest models are statistically
indistinguishable — test AP 0.42–0.43, and the paired bootstrap confidence intervals for every
pairwise difference include zero. The Decision Tree is significantly worse (AP 0.35). In other words,
**complexity did not pay**: Gradient Boosting and Random Forest do not beat a simple linear model.

## 2. Why Logistic Regression is the selected model

The selection rule was fixed **before** any model was fitted (pre-registered in `experiments.PROTOCOL`,
rule 5): among the models whose cross-validated AP is within one standard error of the best, take the
simplest. Gradient Boosting had the highest CV AP (0.4168, SE 0.0097); Random Forest (0.4153) and
Logistic Regression (0.4145) are both inside one standard error of it. By the rule, the simplest of
these — **Logistic Regression** — is selected. This is the *one-standard-error rule* (Breiman et al.,
1984; Hastie, Tibshirani & Friedman, 2009), which deliberately trades a negligible, statistically
insignificant amount of fit for a large gain in simplicity, interpretability and robustness.

Fixing the rule in advance matters: it prevents choosing the metric or model *after* seeing which one
happened to win, which is a common and serious source of over-optimistic results.

## 3. What the analysis can and cannot prove

- **Can claim:** financial and demographic characteristics identify past-year BNPL users *moderately
  well* (ROC-AUC 0.789, AP 0.423 — about 2.7× the no-skill rate of 0.155). Credit-card behaviour,
  self-rated credit standing and age are the strongest signals; demographics alone are weak
  (AP 0.258). Financial strain matters more than income level, and the income relationship is
  non-linear (use peaks in the middle of the income distribution).
- **Cannot claim:** causation. These are cross-sectional associations. Some predictors may *follow*
  BNPL use rather than precede it (reverse causation), so the model describes *who* uses BNPL, not
  *what makes* someone use it. The study is explicitly a consumer-behaviour description, **not** a
  credit-risk, eligibility or targeting tool.

## 4. Class imbalance — the full treatment

The target is imbalanced: only **15.5%** of respondents report BNPL use. Imbalance was addressed in
three complementary ways.

**(a) Metrics that do not reward the majority class.** Accuracy is misleading here: the dummy
classifier that never predicts a user still scores 84.5% accuracy. The **primary metric is therefore
average precision (AP / PR-AUC)**, which focuses on the minority (positive) class; ROC-AUC, Brier
score and F-scores are secondary. This is the standard recommendation for rare-event classification.

**(b) Five balancing strategies, compared fairly.** Each tuned model was trained with five strategies.
Resampling was applied **inside the cross-validation training folds only**, never to the validation or
test data, so the evaluation always reflects the real class ratio (applying SMOTE to the whole dataset
before splitting is a classic leakage mistake and was avoided).

| Strategy | Mechanism | Effect on the minority class |
|---|---|---|
| No balancing | Train on the data as-is | Baseline |
| **Class weights** ("weighted") | `class_weight='balanced'` — minority errors cost more in the loss | No resampling; reweights the objective |
| Random oversampling | Duplicate minority rows | Grows the minority class by copying |
| SMOTENC | Synthesise new minority rows (SMOTE for mixed numeric/categorical) | Grows the minority class with synthetic rows |
| **Random undersampling** | Drop majority rows | Shrinks the majority class |

**Result:** no strategy improved cross-validated AP for any model, and every one of them worsened
probability calibration. For Logistic Regression, CV AP was 0.414 with no balancing versus 0.412
(class weights), 0.409 (oversampling), 0.405 (undersampling) and 0.348 (SMOTENC); the Brier score rose
from 0.11 to about 0.19 under all balancing methods. SMOTENC was worst, consistent with van den
Goorbergh et al. (2022), who show that resampling distorts probabilities without improving
discrimination. **By the pre-registered protocol, no balancing is used and the decision threshold is
tuned instead** — this reaches any desired recall/precision trade-off without distorting the output
probabilities.

**(c) A tuned decision threshold.** Because the probabilities are honest (not resampled), the operating
point is set by choosing a threshold on the validation set, not by resampling. This is the cleaner lever.

### The "weighted" question, resolved

"Weighted" is used in two distinct senses in this project, and both are implemented:
1. **Class weighting** for imbalance — `class_weight='balanced'` (the "Class weights" strategy above).
2. **Survey weighting** — the SHED provides population weights. A sensitivity check fits the final
   model with and without survey weights (`outputs/tables/weight_sensitivity.csv`); the difference in
   validation AP is 0.0002, so the unweighted fit is kept, and separately all headline rates are also
   reported survey-weighted (`outputs/tables/test_metrics_weighted.csv`).

## 5. F1 versus F-beta

The threshold is tuned to maximise **F1** on the validation set — the pre-registered rule — because F1
balances precision and recall symmetrically and needs no extra assumption about their relative cost.

**F-beta** generalises F1: β > 1 weights recall more, β < 1 weights precision more. Because missing a
BNPL user (a false negative) is arguably costlier than a false alarm for a survey-outreach use case,
**F2** (β = 2, recall weighted twice as heavily) is also reported for every model
(`outputs/tables/test_metrics.csv`), together with F0.5. The F2-optimal threshold (0.38) is lower than
the F1-optimal one (0.62) and raises recall to about 81% at lower precision — shown for comparison in
`outputs/tables/threshold_table.csv`, but **not** used, so that the reported operating point follows
the rule that was fixed in advance.

## 6. The deployment override (supervisor feedback)

The evidence above says: do not balance; keep the honest probabilities and move the threshold. On
supervisor request, the imbalance is nevertheless handled explicitly inside the deployed model, which
is **Logistic Regression with class weights** (`class_weight='balanced'`).

This is documented, not hidden. `models/metadata.json` records both `protocol_strategy` (what the
evidence chose: no balancing) and `strategy` (what is deployed: class weights), with the reason.

**The honest trade-off**, visible in the results table:
- Ranking is essentially unchanged: ROC-AUC 0.789, AP 0.423 (vs 0.426 unbalanced).
- Calibration is sacrificed: test Brier rises to **0.184** (from 0.109). The class-weighted model
  outputs a mean probability of about 0.42 against a true rate of 0.155, so its scores still *rank*
  respondents correctly but **overstate** the probability of BNPL use and must not be read as rates.
- It reaches the **same** precision/recall as the unbalanced model (precision 0.38, recall 0.57) — but
  at a threshold of 0.62 instead of 0.23. This demonstrates the key point concretely: balancing and a
  lowered threshold produce the *same* operating point; balancing simply does it at the cost of
  calibration. For any use that needs probabilities (not just a ranking), the unbalanced model with a
  lowered threshold is preferable.

In short: the balancing was applied as requested and the model still works, but the analysis shows it
is not the better choice for this dataset, and that is stated plainly so the result can be defended.

## References (to place in the report's reference list)

- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees.*
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.).
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class
  imbalance corrections for risk prediction models. *Journal of the American Medical Informatics
  Association*, 29(9), 1525–1534.
