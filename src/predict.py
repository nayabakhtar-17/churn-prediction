"""Load the saved model and score customers."""
import time

import joblib
import pandas as pd
import sklearn

from src.config import FEATURES, MODEL_PATH, UNSURE_HIGH, UNSURE_LOW


def load_bundle():
    """Load models/churn_model.joblib. If it is missing or was saved with another
    scikit-learn version (so it cannot be trusted), train it again once."""
    try:
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("sklearn_version") != sklearn.__version__:
            raise ValueError("scikit-learn version changed")
        return bundle
    except Exception:
        from src.train import run
        try:
            return run(write_reports=False, save=True, verbose=False)
        except OSError:                      # read-only disk: keep the model in memory only
            return run(write_reports=False, save=False, verbose=False)


def confidence_label(prob):
    """'Unsure' when the probability is close to 50 %."""
    return "Unsure (borderline)" if UNSURE_LOW <= prob <= UNSURE_HIGH else "Confident"


def score(bundle, features):
    """Return a table with churn probability, predicted class and confidence, plus the time taken (ms)."""
    start = time.perf_counter()
    proba = bundle["pipeline"].predict_proba(features[FEATURES])[:, 1]
    elapsed_ms = (time.perf_counter() - start) * 1000
    out = pd.DataFrame(index=features.index)
    out["churn_probability"] = proba.round(4)
    out["prediction"] = ["Will churn" if p >= bundle["threshold"] else "Will stay" for p in proba]
    out["confidence"] = [confidence_label(p) for p in proba]
    return out, elapsed_ms
