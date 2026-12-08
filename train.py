"""Re-train and save the final model without running the whole notebook.

Usage:  python train.py

Reproduces section 7-8 of notebooks/income_classification.ipynb: same cleaning, same
80/20 stratified split, same tuned HistGradientBoosting parameters, threshold chosen on
out-of-fold training predictions. Use it if the saved model cannot be loaded (for example
because of a different scikit-learn version) - the Streamlit app tells you when.
"""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.features import CATEGORICAL, FEATURES, NUMERIC, RANDOM_STATE, clean, load_raw, split_xy
from src.model import META_PATH, ROOT, make_final_model, save_artifacts

# Best parameters found by GridSearchCV in the notebook (section 4.4)
DEFAULT_PARAMS = {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 15, "l2_regularization": 1.0}


def main():
    old_meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    params = old_meta.get("final_params", DEFAULT_PARAMS)

    X, y = split_xy(clean(load_raw()))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(make_final_model(params), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    threshold = float(thr[int(np.argmax(f1s))])

    model = make_final_model(params).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {"threshold": threshold, "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
               "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
               "roc_auc": roc_auc_score(y_test, proba), "pr_auc": average_precision_score(y_test, proba)}

    if "permutation_importance" in old_meta:
        importance = old_meta["permutation_importance"]
    else:
        pi = permutation_importance(model, X_test, y_test, scoring="f1", n_repeats=5, random_state=RANDOM_STATE)
        importance = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False).to_dict()

    comparison_csv = ROOT / "reports" / "model_comparison.csv"
    comparison = old_meta.get("model_comparison") or (
        pd.read_csv(comparison_csv).to_dict(orient="records") if comparison_csv.exists() else [])

    meta = {
        "final_model": "HistGradientBoostingClassifier", "final_params": params, "threshold": threshold,
        "test_metrics": metrics, "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "model_comparison": comparison, "permutation_importance": importance,
        "category_options": {c: sorted(X_train[c].dropna().unique().tolist()) for c in CATEGORICAL},
        "numeric_ranges": {c: [int(X_train[c].min()), int(X_train[c].max()), int(X_train[c].median())] for c in NUMERIC},
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    }
    save_artifacts(model, threshold, meta)
    print(f"Saved model. Threshold {threshold:.3f}; test F1 {metrics['f1']:.4f}, ROC-AUC {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
