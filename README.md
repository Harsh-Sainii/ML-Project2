# Annual Income Bracket Classification (AIT 511 ML Project II, problem 3.3)

Predict whether a person's annual income is **above \$50K** from demographic and employment attributes,
using the **UCI Adult Census Income** dataset, and serve the model through a **Streamlit** app.

| | |
|---|---|
| Dataset | UCI Adult, 48,842 records, 14 attributes. https://archive.ics.uci.edu/dataset/2/adult (CC BY 4.0) |
| Target | `income`: `>50K` (positive, 24%) vs `<=50K` |
| Final model | HistGradientBoostingClassifier in a scikit-learn pipeline, decision threshold 0.37 |
| Test results | F1 (>50K) 0.730 · ROC-AUC 0.933 · PR-AUC 0.840 · Accuracy 0.860 |

## Project structure
```
├── app.py                         Streamlit application
├── train.py                       Re-trains and saves the final model (no notebook needed)
├── notebooks/
│   └── income_classification.ipynb   EDA, preprocessing, all model experiments, evaluation
├── src/
│   ├── features.py                Data loading, cleaning, preprocessing pipeline (shared)
│   └── model.py                   Final model definition, save/load
├── models/
│   ├── income_model.joblib        Trained pipeline (preprocessing + model) and threshold
│   └── metadata.json              Model comparison, test metrics, importances (used by the app)
├── reports/
│   ├── figures/                   All plots produced by the notebook
│   └── model_comparison.csv       Cross-validation results for every model
├── data/adult.csv                 UCI Adult dataset (adult.data + adult.test combined, with header)
└── requirements.txt
```

## Setup
Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Streamlit app
```bash
streamlit run app.py
```
It opens at http://localhost:8501 and has these pages:
- **Predict:** enter a person's details to get the predicted bracket, P(>50K) and a what-if chart.
- **Model comparison:** cross-validation scores of every model.
- **Final model evaluation:** test metrics, confusion matrix, ROC/PR curves and feature importance.
- **Data insights:** key EDA plots.
- **About & limitations:** intended use, limitations and ethics.

If the app says the model cannot be loaded (for example because of a different scikit-learn version),
rebuild it with:
```bash
python train.py
```

## Reproduce the experiments
```bash
jupyter notebook notebooks/income_classification.ipynb
```
Run all cells. The full run takes about 15 minutes on a laptop; the slowest step is the SVC.
It rewrites `models/` and `reports/`.

## Dataset
`data/adult.csv` is the UCI Adult dataset (`adult.data` and `adult.test` combined, 48,842 rows) with column
names added. It is redistributed under the dataset's CC BY 4.0 licence. To download it yourself, get the files
from https://archive.ics.uci.edu/dataset/2/adult.

## Disclaimer
Educational project. The data is from the 1994 US Census and reflects historical income gaps by gender and race.
The model must not be used to make decisions about real people.
