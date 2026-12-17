"""
Predicting red wine quality from physicochemical measurements.

Runs the whole project end to end:
    python src/pipeline.py

Steps
    1. download the UCI red wine data (1,599 samples, 11 features)
    2. turn the 0-10 sensory score into a binary target (good = score >= 7)
    3. train Logistic Regression, Random Forest and XGBoost
       with SMOTE applied inside the pipeline, so it never sees the test fold
    4. evaluate on a held-out 20%, and repeat without duplicate rows
    5. write the metric tables into results/
"""

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "winequality-red.csv"
RESULTS = ROOT / "results"
URL = ("https://raw.githubusercontent.com/plotly/datasets/master/"
       "winequality-red.csv")
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Download the dataset on first run, then read it."""
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        print("downloading the dataset ...")
        urllib.request.urlretrieve(URL, DATA)
    df = pd.read_csv(DATA)
    df.columns = [c.strip() for c in df.columns]
    # quality is a 0-10 score from a sensory panel; 7 and above counts as good
    df["good"] = (df["quality"] >= 7).astype(int)
    return df


def build_models() -> dict:
    """One pipeline per model. SMOTE sits inside, so it only ever
    resamples the training fold - resampling before the split would
    leak synthetic copies of test wines into training."""

    def pipe(model, scale=False):
        steps = []
        if scale:                      # only the linear model needs scaling
            steps.append(("scaler", StandardScaler()))
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        steps.append(("model", model))
        return ImbPipeline(steps)

    return {
        "Logistic Regression": pipe(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            scale=True),
        "Random Forest": pipe(
            RandomForestClassifier(n_estimators=400, n_jobs=-1,
                                   random_state=RANDOM_STATE)),
        "XGBoost": pipe(
            XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.1,
                          subsample=0.9, colsample_bytree=0.9,
                          eval_metric="logloss", n_jobs=-1,
                          random_state=RANDOM_STATE)),
    }


def evaluate(df: pd.DataFrame, features: list, label: str) -> pd.DataFrame:
    """Train every model on an 80/20 stratified split and score it."""
    X, y = df[features], df["good"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"\n--- {label} ---")
    print(f"train {len(X_tr)}  test {len(X_te)}  "
          f"positives in test {int(y_te.sum())}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, p in build_models().items():
        cv_auc = cross_val_score(p, X_tr, y_tr, cv=cv,
                                 scoring="roc_auc", n_jobs=-1)
        p.fit(X_tr, y_tr)
        fitted[name] = p
        pred = p.predict(X_te)
        prob = p.predict_proba(X_te)[:, 1]
        rows.append({
            "Model": name,
            "CV ROC-AUC": cv_auc.mean(),
            "CV std": cv_auc.std(),
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "Test ROC-AUC": roc_auc_score(y_te, prob),
        })

    res = pd.DataFrame(rows).set_index("Model").round(3)
    print(res.to_string())
    print(f"majority-class baseline accuracy: {1 - y_te.mean():.3f}")

    best = res["Test ROC-AUC"].idxmax()
    print(f"\nbest by ROC-AUC: {best}")
    print(confusion_matrix(y_te, fitted[best].predict(X_te)))
    print(classification_report(y_te, fitted[best].predict(X_te),
                                target_names=["not good", "good"], digits=3))
    return res, fitted


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load_data()
    features = [c for c in df.columns if c not in ("quality", "good")]
    print(f"{len(df)} wines, {len(features)} features, "
          f"{df['good'].mean():.1%} labelled good, "
          f"{df.duplicated().sum()} duplicate rows")

    res_all, fitted = evaluate(df, features, "all rows")

    # The dataset holds 240 identical rows. A random split can put copies of
    # the same wine in both train and test, which flatters the tree models.
    res_dedup, _ = evaluate(df.drop_duplicates().reset_index(drop=True),
                            features, "duplicates removed")

    comparison = res_all[["Accuracy", "Recall", "Test ROC-AUC"]].join(
        res_dedup[["Accuracy", "Recall", "Test ROC-AUC"]], rsuffix=" (dedup)")
    print("\n--- effect of the duplicate rows ---")
    print(comparison.to_string())

    res_dedup.to_csv(RESULTS / "model_results.csv")
    comparison.to_csv(RESULTS / "duplicates_check.csv")
    importance = pd.Series(
        fitted["Random Forest"].named_steps["model"].feature_importances_,
        index=features).sort_values(ascending=False)
    importance.to_frame("importance").to_csv(RESULTS / "feature_importance.csv")
    print(f"\nwrote the metric tables into {RESULTS}")


if __name__ == "__main__":
    main()
