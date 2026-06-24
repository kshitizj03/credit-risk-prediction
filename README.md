# Credit Risk Prediction

Predicts whether a credit-card client will **default on their next payment**, using the
[Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
dataset (30,000 real clients, 23 features).

A small end-to-end machine-learning pipeline: exploratory data analysis, preprocessing,
model training, and evaluation — built to explore credit-risk modelling, which is core to
lending and NBFC decisioning.

## What it does
- **EDA** — class balance, missing values, and target distribution.
- **Feature engineering** — domain features such as credit utilisation, payment-to-bill
  ratio, and number of delinquent months.
- **Models** — Logistic Regression, Random Forest, and Gradient Boosting, all with class
  weighting, compared via **5-fold stratified cross-validation** on ROC-AUC.
- **Tuning** — randomized hyperparameter search for the gradient booster.
- **Evaluation** — ROC-AUC and PR-AUC (suited to imbalance), precision/recall, confusion
  matrices, and a ROC-curve comparison.
- **Interpretability** — top predictors via model-agnostic permutation importance.

## Results
On a held-out test set, tuned **Gradient Boosting reached ~0.78 ROC-AUC** (vs 0.76 Random
Forest, 0.75 Logistic Regression). The strongest predictor was `months_delinquent`, an
engineered feature, ahead of all raw columns — followed by recent repayment status and
credit utilisation.

## Stack
Python, pandas, NumPy, scikit-learn, Matplotlib.

## Run it
```bash
# 1. Download UCI_Credit_Card.csv from the Kaggle link above into data/
# 2. Install dependencies
pip install -r requirements.txt
# 3. Run
python credit_risk.py
```
Plots are written to `outputs/` and metrics are printed to the console.

## Outputs
Charts are written to `outputs/`: class balance, per-model confusion matrices, a ROC-curve
comparison of all three models, and the top-10 permutation feature importances.
