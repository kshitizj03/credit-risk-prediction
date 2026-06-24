"""
Credit Risk Prediction
=======================
Predict whether a credit-card client will default on their next payment,
using the "Default of Credit Card Clients" dataset (30,000 clients, 23 features).

Pipeline:
    load -> EDA -> domain feature engineering -> model comparison with 5-fold
    cross-validation (Logistic Regression, Random Forest, Gradient Boosting)
    -> hyperparameter tuning -> evaluation (ROC-AUC, PR-AUC, confusion matrix,
    permutation feature importance).

Usage:
    python credit_risk.py
Place the dataset CSV at: data/UCI_Credit_Card.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save plots to files without needing a display
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    RandomizedSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay,
)

# ---------------------------------------------------------------------------
# Config -- change these if you use a different credit dataset
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/UCI_Credit_Card.csv")
TARGET_COL = "default.payment.next.month"  # 1 = defaulted, 0 = paid
ID_COL = "ID"                              # dropped if present
OUTPUT_DIR = Path("outputs")
RANDOM_STATE = 42

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}.\n"
            "Download 'UCI_Credit_Card.csv' from "
            "https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset "
            "and place it in the data/ folder."
        )
    df = pd.read_csv(DATA_PATH)
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain-informed features that capture credit behaviour better than raw columns."""
    df = df.copy()
    # How much of the credit limit is being used (higher = riskier)
    df["credit_utilization"] = df["BILL_AMT1"] / (df["LIMIT_BAL"] + 1)
    # Average billing and repayment behaviour across the 6 months
    df["avg_bill"] = df[BILL_COLS].mean(axis=1)
    df["avg_payment"] = df[PAYAMT_COLS].mean(axis=1)
    # Share of the bill the client actually pays (lower = riskier)
    df["pay_to_bill_ratio"] = df["avg_payment"] / (df["avg_bill"].abs() + 1)
    # Delinquency signals from repayment-status columns
    df["months_delinquent"] = (df[PAY_COLS] > 0).sum(axis=1)
    df["max_delinquency"] = df[PAY_COLS].max(axis=1)
    return df


def explore(df: pd.DataFrame) -> None:
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    rate = df[TARGET_COL].mean()
    print(f"Default rate: {rate:.1%} ({int(df[TARGET_COL].sum())} defaults)")
    print(f"Missing values: {int(df.isna().sum().sum())}")

    plt.figure(figsize=(5, 4))
    df[TARGET_COL].value_counts().sort_index().plot(kind="bar", color=["#4C72B0", "#C44E52"])
    plt.xticks([0, 1], ["No default (0)", "Default (1)"], rotation=0)
    plt.title("Class Balance"); plt.ylabel("Clients"); plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_balance.png", dpi=120); plt.close()


def cross_validate_models(X, y) -> None:
    """Compare models with 5-fold stratified CV on ROC-AUC (robust to one lucky split)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    print("\n=== 5-fold CV (ROC-AUC) ===")
    for name, model in candidates.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        print(f"{name:22s}: {scores.mean():.3f} +/- {scores.std():.3f}")


def tune_gradient_boosting(X_train, y_train):
    """Randomized hyperparameter search for the gradient booster."""
    param_dist = {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [None, 3, 5, 7],
        "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 0.1, 1.0],
        "min_samples_leaf": [20, 50],
    }
    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        param_distributions=param_dist,
        n_iter=15,
        scoring="roc_auc",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"\nBest GB params: {search.best_params_}")
    print(f"Best CV ROC-AUC: {search.best_score_:.3f}")
    return search.best_estimator_


def evaluate(name, model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)  # PR-AUC: better for imbalance
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.3f}   ROC-AUC: {auc:.3f}   PR-AUC: {ap:.3f}")
    print(classification_report(y_test, preds, digits=3))

    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name} -- Confusion Matrix"); plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"confusion_{name.replace(' ', '_').lower()}.png", dpi=120)
    plt.close()
    return {"model": name, "accuracy": round(acc, 3), "roc_auc": round(auc, 3), "pr_auc": round(ap, 3)}


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = engineer_features(load_data())
    explore(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 1) Compare models with cross-validation
    cross_validate_models(X_train, y_train)

    # 2) Tune the best family (gradient boosting) and evaluate on the held-out test set
    best_gb = tune_gradient_boosting(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train, y_train)
    logreg = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
    ).fit(X_train, y_train)

    results = [
        evaluate("Logistic Regression", logreg, X_test, y_test),
        evaluate("Random Forest", rf, X_test, y_test),
        evaluate("Gradient Boosting (tuned)", best_gb, X_test, y_test),
    ]

    # 3) Permutation feature importance for the best model (model-agnostic, honest)
    perm = permutation_importance(
        best_gb, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1
    )
    imp = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False).head(10)
    plt.figure(figsize=(6, 4))
    imp.sort_values().plot(kind="barh", color="#8172B3")
    plt.title("Top 10 Features (permutation importance, Gradient Boosting)")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=120); plt.close()

    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_estimator(logreg, X_test, y_test, ax=ax, name="Logistic Regression")
    RocCurveDisplay.from_estimator(rf, X_test, y_test, ax=ax, name="Random Forest")
    RocCurveDisplay.from_estimator(best_gb, X_test, y_test, ax=ax, name="Gradient Boosting")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC Curve Comparison"); plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=120); plt.close()

    print("\n=== Summary (test set) ===")
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nTop predictors: {', '.join(imp.head(5).index)}")
    print(f"Plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
