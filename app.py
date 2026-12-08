"""Streamlit app: Annual Income Bracket Classification (AIT 511 Project II, problem 3.3).

Run:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.features import CATEGORICAL, FEATURES
from src.model import MODEL_PATH, load_artifacts

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "reports" / "figures"

EDUCATION_LEVELS = {
    1: "Preschool", 2: "1st-4th", 3: "5th-6th", 4: "7th-8th", 5: "9th", 6: "10th", 7: "11th", 8: "12th",
    9: "HS-grad", 10: "Some-college", 11: "Assoc-voc", 12: "Assoc-acdm", 13: "Bachelors", 14: "Masters",
    15: "Prof-school", 16: "Doctorate",
}

st.set_page_config(page_title="Income Bracket Classifier", page_icon="💼", layout="wide")


@st.cache_resource
def get_model():
    return load_artifacts()


if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` once from the project folder, then reload this page.")
    st.stop()

try:
    pipeline, threshold, meta = get_model()
except Exception as e:  # e.g. scikit-learn version mismatch
    st.error(f"Could not load the saved model ({type(e).__name__}: {e}). "
             "Run `python train.py` to rebuild it with your installed library versions, then reload.")
    st.stop()

st.sidebar.title("Income Bracket Classifier")
page = st.sidebar.radio("Go to", ["Predict", "Model comparison", "Final model evaluation", "Data insights", "About & limitations"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Model: {meta['final_model']}  \nDecision threshold: {threshold:.2f}  \n"
                   f"Trained on {meta['n_train']:,} records (UCI Adult Census)")
st.sidebar.caption("Educational project. Not for real decisions about people.")


# ---------------------------------------------------------------- Predict
if page == "Predict":
    st.title("Predict an income bracket")
    st.write("Enter a person's details. The model estimates the probability that their annual income is "
             "**above \\$50K** (1994 US Census definition).")

    opts = meta["category_options"]
    rng = meta["numeric_ranges"]

    def pick(label, col, default):
        values = opts[col]
        return st.selectbox(label, values, index=values.index(default) if default in values else 0)

    with st.form("person"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Age", rng["age"][0], rng["age"][1], 38)
            edu_name = st.selectbox("Education", list(EDUCATION_LEVELS.values()), index=12)
            hours = st.slider("Hours worked per week", rng["hours_per_week"][0], rng["hours_per_week"][1], 40)
            sex = pick("Sex", "sex", "Male")
        with c2:
            workclass = pick("Work class", "workclass", "Private")
            occupation = pick("Occupation", "occupation", "Prof-specialty")
            marital = pick("Marital status", "marital_status", "Married-civ-spouse")
            relationship = pick("Relationship in household", "relationship", "Husband")
        with c3:
            race = pick("Race", "race", "White")
            country = pick("Native country", "native_country", "United-States")
            gain = st.number_input("Capital gain (USD / year)", min_value=0, max_value=99999, value=0, step=500)
            loss = st.number_input("Capital loss (USD / year)", min_value=0, max_value=5000, value=0, step=100)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        edu_num = [k for k, v in EDUCATION_LEVELS.items() if v == edu_name][0]
        row = pd.DataFrame([{
            "age": age, "education_num": edu_num, "capital_gain": gain, "capital_loss": loss, "hours_per_week": hours,
            "workclass": workclass, "marital_status": marital, "occupation": occupation, "relationship": relationship,
            "race": race, "sex": sex, "native_country": country,
        }])[FEATURES]
        proba = float(pipeline.predict_proba(row)[0, 1])
        label = ">50K" if proba >= threshold else "<=50K"

        st.markdown("---")
        a, b, c = st.columns(3)
        a.metric("Predicted bracket", label)
        b.metric("P(income > 50K)", f"{proba:.1%}")
        c.metric("P(income ≤ 50K)", f"{1 - proba:.1%}")
        st.progress(proba, text=f"Probability of >50K: {proba:.1%} (decision threshold {threshold:.0%})")
        if abs(proba - threshold) < 0.1:
            st.info("This prediction is close to the decision threshold, so treat it as uncertain.")
        st.caption("The threshold was tuned on cross-validated training predictions to maximise F1 for the >50K class "
                   "(the data is imbalanced: only ~24% earn >50K), so it is lower than 50%.")

        with st.expander("What-if: how does the probability change with hours worked?"):
            hrs = np.arange(10, 81, 5)
            what_if = pd.concat([row.assign(hours_per_week=h) for h in hrs], ignore_index=True)
            p = pipeline.predict_proba(what_if)[:, 1]
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(hrs, p, marker="o"); ax.axhline(threshold, color="red", ls="--", label="threshold")
            ax.set_xlabel("hours per week"); ax.set_ylabel("P(>50K)"); ax.set_ylim(0, 1); ax.legend()
            st.pyplot(fig)


# ---------------------------------------------------------------- Model comparison
elif page == "Model comparison":
    st.title("Model comparison")
    st.write("Every model was tuned with GridSearchCV and evaluated with the same **5-fold stratified "
             "cross-validation on the training set**. Primary metric: **F1 of the >50K class**.")
    comp = pd.DataFrame(meta["model_comparison"])
    show = comp.rename(columns={"f1": "F1", "f1_std": "F1 std", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                                "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                                "fit_time_s": "Fit time (s)"})
    st.dataframe(show.style.format({c: "{:.4f}" for c in ["F1", "F1 std", "ROC-AUC", "PR-AUC", "Accuracy",
                                                          "Precision", "Recall"]} | {"Fit time (s)": "{:.1f}"})
                 .highlight_max(subset=["F1", "ROC-AUC", "PR-AUC"], props="background-color: #1e7b4f; color: white; font-weight: bold"),
                 width="stretch", hide_index=True)
    chart = comp[comp.model != "Baseline (majority class)"].set_index("model")[["f1", "roc_auc", "pr_auc"]]
    chart = chart.rename(columns={"f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}).sort_values("F1")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(chart))
    for i, (col, colour) in enumerate([("F1", "#4c72b0"), ("PR-AUC", "#55a868"), ("ROC-AUC", "#dd8452")]):
        ax.barh(y + (i - 1) * 0.27, chart[col], height=0.27, label=col, color=colour)
    ax.set_yticks(y, chart.index)
    ax.set_xlim(0.55, 0.95)
    ax.set_xlabel("5-fold cross-validation score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    st.pyplot(fig)
    st.caption("Gradient-boosted trees perform best: income depends on interactions and thresholds "
               "(e.g. capital gain > 0) that tree ensembles capture without manual feature engineering.")


# ---------------------------------------------------------------- Evaluation
elif page == "Final model evaluation":
    st.title("Final model: held-out test set")
    m = meta["test_metrics"]
    st.write(f"**{meta['final_model']}**, evaluated once on the held-out test set ({meta['n_test']:,} records), "
             f"decision threshold {m['threshold']:.2f}.")
    cols = st.columns(6)
    for col, (k, name) in zip(cols, [("f1", "F1 (>50K)"), ("precision", "Precision"), ("recall", "Recall"),
                                     ("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]):
        col.metric(name, f"{m[k]:.3f}")

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Confusion matrix")
        cm = np.array(meta["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        ax.set_xticks([0, 1], ["<=50K", ">50K"]); ax.set_yticks([0, 1], ["<=50K", ">50K"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual")
        st.pyplot(fig)
    with right:
        st.subheader("Feature importance (permutation)")
        imp = pd.Series(meta["permutation_importance"]).sort_values()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        imp.plot.barh(ax=ax, color="#4c72b0"); ax.set_xlabel("drop in F1 when the feature is shuffled")
        st.pyplot(fig)
    if (FIG / "12_test_evaluation.png").exists():
        st.subheader("ROC and precision-recall curves")
        st.image(str(FIG / "12_test_evaluation.png"), width="stretch")


# ---------------------------------------------------------------- Data insights
elif page == "Data insights":
    st.title("Data insights (EDA)")
    for name, caption in [
        ("01_target_distribution", "Imbalanced target: about 24% earn >50K."),
        ("05_categorical_rates", "Share earning >50K by category (red line = overall rate)."),
        ("02_numeric_distributions", "Numeric features by income class; capital gain/loss are heavily skewed."),
        ("07_threshold_tuning", "Choosing the decision threshold that maximises F1."),
        ("10_pca", "PCA: variance is spread over many components; classes overlap."),
    ]:
        if (FIG / f"{name}.png").exists():
            st.image(str(FIG / f"{name}.png"), caption=caption, width="stretch")


# ---------------------------------------------------------------- About
else:
    st.title("About this project")
    st.markdown("""
**Problem (AIT 511 Project II, 3.3):** predict whether a person's annual income exceeds \\$50K from attributes such
as age, education, occupation, working hours and employment characteristics.

**Data:** UCI Adult Census Income dataset, extracted from the **1994** US Census (48,842 records).
Source: https://archive.ics.uci.edu/dataset/2/adult

**Model:** a scikit-learn pipeline (imputation, ordinal encoding, gradient-boosted trees) with a decision
threshold tuned for F1 on the imbalanced target. Selected after comparing Logistic Regression (L1/L2), Naive Bayes,
LDA, Decision Tree, Random Forest, Gradient Boosting, Hist Gradient Boosting and SVC with 5-fold cross-validation.

**Intended use:** demonstrating a complete supervised machine-learning workflow for a course project.

**Limitations:**
- The data is from 1994. Incomes, inflation and the labour market have changed, and \\$50K in 1994 is not \\$50K today.
- It covers the US only, and some groups (certain countries, races, occupations) have very few records.
- The model sees only 12 attributes. It knows nothing about wealth, region, industry or experience, so many
  people near the threshold are misclassified.
- The data reflects historical gender and racial income gaps, and the model reproduces them.

**Ethics:** this model must **not** be used to make or support decisions about real individuals
(credit, hiring, salary, benefits). Predictions are educational estimates only.
""")
