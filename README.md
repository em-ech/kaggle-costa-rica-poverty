# kaggle-costa-rica-poverty

Multi-class classification of Costa Rican households into four poverty levels, submitted to the Kaggle competition **[Costa Rican Household Poverty Level Prediction](https://www.kaggle.com/competitions/costa-rican-household-poverty-prediction)**, originally hosted by the Inter-American Development Bank (IDB).

## Competition context

The IDB asked the Kaggle community to improve on the **Proxy Means Test (PMT)** — a classic econometric tool used across Latin America to identify families eligible for social aid when formal income records are unavailable. Households are classified using *observable* attributes: wall material, ceiling material, appliance counts, number of rooms per person, education levels, and similar. The four target classes are:

1. Extreme poverty
2. Moderate poverty
3. Vulnerable
4. Non-vulnerable

**Scoring is Macro F1**, not accuracy. This matters: the dataset is heavily imbalanced toward "non-vulnerable", so an accuracy-optimized model would learn to ignore the very households the program is meant to identify. Macro F1 weights each class equally regardless of frequency, forcing the model to do well on extreme poverty too.

## Approach

End-to-end pipeline in `HW2_Costa_Rica.ipynb`:

1. **EDA** — Verify household-level label consistency (some households have multiple labels in the raw data; we keep only the head-of-household row's label and propagate it). Audit missingness and the `object` columns that mix numeric values with `"yes"` / `"no"` strings.
2. **Cleaning** — Cast strings to numerics, impute structurally missing fields (`v2a1` rent, `v18q1` tablets, `rez_esc` schooling lag, `meaneduc`), drop redundant squared-of-X columns.
3. **Feature engineering** — Per-capita features (rooms per person, dependents per adult), education aggregates per household, asset indices.
4. **Models** — Five base learners with diverse inductive biases:
   - LightGBM
   - XGBoost
   - CatBoost
   - Random Forest
   - Logistic Regression (regularized)
5. **Validation** — `GroupKFold` by `idhogar` so members of the same household never split across train and validation folds (a common leakage trap in this dataset).
6. **Ensembling** — Soft voting, weighted voting, and stacking on top of the five base models. The "wisdom of the crowds" only pays off because the base models genuinely disagree on hard cases.

The final submission is the ensemble's prediction at the individual level, derived from the household-level prediction.

## Submission

`submission.csv` — final ensemble predictions, Kaggle format (`Id,Target`).

## Reproducing

The dataset is gitignored. Get it from the [competition data tab](https://www.kaggle.com/competitions/costa-rican-household-poverty-prediction/data) and unzip into the repo root:

```
HW2/
  costa-rican-household-poverty-prediction/
    train.csv
    test.csv
    sample_submission.csv
```

The notebook auto-detects whether it's running on Kaggle (looking under `/kaggle/input/`) or locally.

`kernel-metadata.json` is included so the notebook can be pushed directly to Kaggle as a kernel via `kaggle kernels push`.

## Key takeaways

- Group-aware cross-validation moved local CV F1 closer to the public leaderboard. Without grouping, household leakage inflated CV scores by several points.
- CatBoost handled the categorical-heavy schema with the least preprocessing. LightGBM was the fastest. The ensemble beat any single base model on Macro F1.
- Class imbalance is the real adversary here, not feature engineering — undersampling and class weights had more impact than adding new features.

## Stack

`lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`.
