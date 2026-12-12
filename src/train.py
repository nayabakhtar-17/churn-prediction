"""Train, tune, compare and save the churn models.

Run from the project root:   python -m src.train

Order of events (this is what the report must describe):
 1. Stratified 80:20 train/test split (seed 42). The test set is NOT touched again
    until step 4.
 2. Baseline = majority-class classifier.
 3. Logistic Regression, Decision Tree, Random Forest are tuned with 5-fold
    stratified cross-validation on the TRAINING part only (validation folds),
    scored by F1 of the churn class. Preprocessing is inside the pipeline, so it is
    re-fitted on each training fold (no leakage).
 4. The test set is used ONCE to report the final numbers of every model.
 5. The model with the best validation F1 (not test F1) is saved for the app.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import evaluate as ev
from src.config import (CV_FOLDS, DECISION_THRESHOLD, FEATURES, FIGURES_DIR, MODEL_PATH,
                        RANDOM_STATE, REPORTS_DIR, TARGET_F1, TARGET_RECALL, TEST_SIZE)
from src.data import get_xy, load_raw
from src.features import build_preprocessor

warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-learn deprecation chatter


def candidates():
    """The three models from the proposal and their tuning grids."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"model__max_depth": [3, 5, 7, 10], "model__min_samples_leaf": [5, 20, 50],
             "model__class_weight": [None, "balanced"]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            {"model__max_depth": [8, 12], "model__min_samples_leaf": [5, 10],
             "model__class_weight": [None, "balanced"]}),
    }


def make_pipeline(model):
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def feature_importance(pipeline):
    """Relative importance per encoded feature (tree importance or |coefficient|)."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    values = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_[0])
    out = pd.DataFrame({"feature": names, "importance": values})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def measure_latency(pipeline, X_test):
    """Prediction time: one customer, and 1,000 customers at once (milliseconds)."""
    one = X_test.iloc[[0]]
    start = time.perf_counter()
    for _ in range(50):
        pipeline.predict_proba(one)
    single = (time.perf_counter() - start) / 50 * 1000
    batch = X_test.sample(n=min(1000, len(X_test)), replace=True, random_state=RANDOM_STATE)
    start = time.perf_counter()
    pipeline.predict_proba(batch)
    return {"single_customer_ms": round(single, 2), "batch_1000_ms": round((time.perf_counter() - start) * 1000, 2)}


def run(write_reports=True, save=True, verbose=True):
    """Full experiment. Returns the bundle that the app loads."""
    log = print if verbose else (lambda *a, **k: None)
    X, y = get_xy(load_raw())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    log(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  churn rate: {y.mean():.3f}")

    rows, test_proba, fitted = [], {}, {}

    # --- baseline: always predict the majority class (Stay)
    baseline = make_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    base_proba = baseline.predict_proba(X_test)[:, 1]
    rows.append({"model": "Baseline (majority class)", "best_params": {}, "train_f1": 0.0, "cv_f1": 0.0,
                 "fit_seconds": 0.0, **ev.compute_metrics(y_test, base_proba)})

    # --- tuned models
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for name, (model, grid) in candidates().items():
        log(f"Tuning {name} ...")
        start = time.perf_counter()
        search = GridSearchCV(make_pipeline(model), grid, scoring="f1", cv=cv,
                              n_jobs=-1, return_train_score=True).fit(X_train, y_train)
        seconds = time.perf_counter() - start
        proba = search.best_estimator_.predict_proba(X_test)[:, 1]        # test set used once
        fitted[name], test_proba[name] = search.best_estimator_, proba
        rows.append({
            "model": name,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "train_f1": float(search.cv_results_["mean_train_score"][search.best_index_]),
            "cv_f1": float(search.best_score_),            # validation F1 (used to choose the model)
            "fit_seconds": round(seconds, 1),
            **ev.compute_metrics(y_test, proba)})
        log(f"  validation F1 {search.best_score_:.3f} | test F1 {rows[-1]['f1']:.3f} | recall {rows[-1]['recall']:.3f}")

    table = pd.DataFrame(rows)
    tuned = table[table["model"] != "Baseline (majority class)"]
    selected = tuned.loc[tuned["cv_f1"].idxmax(), "model"]          # chosen on validation, not test
    best = fitted[selected]
    sel_row = table[table["model"] == selected].iloc[0]
    latency = measure_latency(best, X_test)

    bundle = {
        "pipeline": best, "model_name": selected, "threshold": DECISION_THRESHOLD,
        "features": FEATURES, "sklearn_version": sklearn.__version__,
    }
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH, compress=3)
        log(f"Saved model: {MODEL_PATH}")

    if write_reports:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        errors, error_summary = ev.error_analysis(X_test, y_test, test_proba[selected])
        groups = ev.group_metrics(X_test, y_test, test_proba[selected])
        importance = feature_importance(best)
        metrics = {
            "random_state": RANDOM_STATE, "n_train": int(len(X_train)), "n_test": int(len(X_test)),
            "churn_rate_overall": float(y.mean()),
            "targets": {"f1": TARGET_F1, "recall": TARGET_RECALL},
            "selected_model": selected, "selection_rule": "highest 5-fold validation F1 on the training set",
            "selected_meets_f1_target": bool(sel_row["f1"] >= TARGET_F1),
            "selected_meets_recall_target": bool(sel_row["recall"] >= TARGET_RECALL),
            "decision_threshold": DECISION_THRESHOLD, "latency_ms": latency,
            "library_versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
            "models": json.loads(table.to_json(orient="records")),
            "n_errors_selected_model": int(len(errors)),
        }
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        table.drop(columns=["confusion_matrix"]).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
        errors.to_csv(REPORTS_DIR / "error_analysis.csv", index=False)
        error_summary.to_csv(REPORTS_DIR / "error_summary.csv", index=False)
        groups.to_csv(REPORTS_DIR / "group_metrics.csv", index=False)
        importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
        ev.plot_confusion_matrices(test_proba, y_test)
        ev.plot_roc({**test_proba}, y_test)
        ev.plot_metric_bars(table)
        ev.plot_feature_importance(importance, selected)
        pretty = table[["model", "train_f1", "cv_f1", "accuracy", "precision", "recall", "f1", "roc_auc"]].round(3)
        (REPORTS_DIR / "results_table.md").write_text(_markdown_table(pretty), encoding="utf-8")
        log("\n" + pretty.to_string(index=False))
        log(f"\nSelected model: {selected}  | F1 target met: {metrics['selected_meets_f1_target']}"
            f" | recall target met: {metrics['selected_meets_recall_target']}")
        log(f"Wrong test predictions (for error analysis): {len(errors)}  | latency: {latency}")
    return bundle


def _markdown_table(df):
    """Tiny DataFrame -> markdown converter (no extra dependency)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
