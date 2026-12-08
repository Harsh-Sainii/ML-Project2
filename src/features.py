"""Shared data loading and preprocessing for the Adult income project.

Used by the notebook, train.py and the Streamlit app so that every part of the
project cleans and encodes the data in exactly the same way.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "adult.csv"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
TARGET = "income"
POSITIVE_LABEL = ">50K"
RANDOM_STATE = 42

# Inputs the model uses. fnlwgt (census sampling weight) and education (a text
# copy of education_num) are dropped - see the report for the reasoning.
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
SKEWED = ["capital_gain", "capital_loss"]  # log1p transformed
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
FEATURES = NUMERIC + CATEGORICAL

# Native country has 41 values, most of them tiny. Keep the frequent ones.
TOP_COUNTRIES = ["United-States", "Mexico", "Philippines", "Germany", "Puerto-Rico", "Canada",
                 "India", "El-Salvador", "Cuba", "England", "China"]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV, turn '?' into missing values and strip stray spaces."""
    df = pd.read_csv(path, skipinitialspace=True, na_values="?")
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].str.strip()
    df[TARGET] = df[TARGET].str.replace(".", "", regex=False)  # adult.test writes ">50K."
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning that does not learn anything from the data (no leakage)."""
    df = df.drop_duplicates().reset_index(drop=True)
    df["native_country"] = df["native_country"].where(
        df["native_country"].isin(TOP_COUNTRIES) | df["native_country"].isna(), "Other")
    return df


def split_xy(df: pd.DataFrame):
    X = df[FEATURES].copy()
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)
    return X, y


def _log1p(x):
    return np.log1p(x)


def numeric_pipeline(scale: bool = True) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median"))]
    return Pipeline(steps + ([("scale", StandardScaler())] if scale else []))


def build_preprocessor(encoding: str = "onehot", scale: bool = True) -> ColumnTransformer:
    """Fitted inside every CV fold / pipeline, so it only ever sees training data.

    encoding: "onehot" (for linear models, NB, LDA, SVC) or "ordinal" (for trees).
    Missing categories become their own level "Missing" - in this dataset a
    missing occupation is informative (mostly people not in the labour force).
    """
    skewed = Pipeline([("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                       ("num", numeric_pipeline(scale))])
    plain = [c for c in NUMERIC if c not in SKEWED]
    cat_impute = SimpleImputer(strategy="constant", fill_value="Missing")
    if encoding == "onehot":
        cat = Pipeline([("impute", cat_impute),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    elif encoding == "ordinal":
        cat = Pipeline([("impute", cat_impute),
                        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    else:
        raise ValueError(encoding)
    return ColumnTransformer([
        ("num", numeric_pipeline(scale), plain),
        ("skewed", skewed, SKEWED),
        ("cat", cat, CATEGORICAL),
    ], verbose_feature_names_out=False)
