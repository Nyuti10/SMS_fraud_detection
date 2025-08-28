# inference.py  (paste this file content, overwrite existing inference.py)
import joblib
from typing import List
from pathlib import Path

BASE = Path(__file__).resolve().parent
PIPE_PATH = BASE / "pipeline.pkl"
MODEL_PATH = BASE / "model.pkl"
VECT_PATH = BASE / "vectorizer.pkl"

_pipeline = None
_model = None
_vectorizer = None

# Prefer the single fitted pipeline (vectorizer + model together)
if PIPE_PATH.exists():
    _pipeline = joblib.load(PIPE_PATH)
else:
    # If no pipeline, try the separate parts (only if they are fitted)
    if MODEL_PATH.exists() and VECT_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VECT_PATH)
        # quick fitted checks (will raise if unfitted)
        try:
            _vectorizer.transform(["__sanity_test__"])
        except Exception as e:
            raise RuntimeError(
                f"Vectorizer transform failed — maybe it's not fitted. Error: {e}\n"
                "Recommend re-exporting a fitted pipeline from Colab using joblib.dump(pipeline, 'pipeline.pkl')."
            )
        # check model fitted
        from sklearn.utils.validation import check_is_fitted
        try:
            check_is_fitted(_model)
        except Exception as e:
            raise RuntimeError(
                f"Model object appears NOT fitted. Error: {e}\n"
                "Please export a fitted pipeline from Colab (see instructions)."
            )
    else:
        raise FileNotFoundError(
            f"No pipeline found at: {PIPE_PATH}\n"
            f"Missing model/vectorizer pair at: {MODEL_PATH} and {VECT_PATH}.\n"
            "Place pipeline.pkl OR both model.pkl and vectorizer.pkl in this folder."
        )

def predict_texts(texts: List[str]):
    if _pipeline is not None:
        preds = _pipeline.predict(texts)
        probs = _pipeline.predict_proba(texts) if hasattr(_pipeline, "predict_proba") else None
    else:
        X = _vectorizer.transform(texts)
        preds = _model.predict(X)
        probs = _model.predict_proba(X) if hasattr(_model, "predict_proba") else None
    return preds, probs
