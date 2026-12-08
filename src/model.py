"""Final model definition and artefact saving, shared by the notebook and train.py."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from .features import RANDOM_STATE, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "income_model.joblib"
META_PATH = MODEL_DIR / "metadata.json"


def make_final_model(params: dict | None = None) -> Pipeline:
    """Preprocessing + HistGradientBoosting in one pipeline (the selected model)."""
    params = params or {}
    clf = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    return Pipeline([("prep", build_preprocessor("ordinal", scale=False)), ("model", clf)])


def save_artifacts(pipeline: Pipeline, threshold: float, metadata: dict) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": float(threshold)}, MODEL_PATH)
    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=_to_builtin)


def load_artifacts():
    bundle = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return bundle["pipeline"], bundle["threshold"], meta


def _to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
