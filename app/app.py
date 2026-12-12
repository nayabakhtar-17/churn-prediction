"""Churn Predictor - Streamlit dashboard (Track B).

Run from the project root:   streamlit run app/app.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # lets "from src..." work on any host

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, REPORTS_DIR, UNSURE_HIGH, UNSURE_LOW
from src.data import allowed_values, row_problems, validate_upload
from src.predict import confidence_label, load_bundle, score

SAMPLE_CSV = ROOT / "data" / "sample_customers.csv"
YES_NO = ["No", "Yes"]


@st.cache_resource(show_spinner="Loading the model (first start can take a minute)...")
def get_bundle():
    return load_bundle()


@st.cache_data
def get_metrics():
    path = REPORTS_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pick(label, column, container, default=None):
    """Select box whose options are the categories seen in the training data."""
    options = allowed_values()[column]
    index = options.index(default) if default in options else 0
    return container.selectbox(label, options, index=index)


# ------------------------------------------------------------------ tab 1
def tab_single(bundle):
    st.subheader("Predict one customer")
    st.caption("Fill in the customer's details, then press **Predict**.")
    left, right = st.columns(2)
    tenure = left.number_input("Tenure (months with the company)", 0, 100, 12)
    monthly = right.number_input("Monthly charges ($)", 0.0, 500.0, 70.0, step=0.5)
    total = left.number_input("Total charges so far ($)", 0.0, 20000.0, float(round(tenure * monthly, 2)), step=10.0)
    contract = pick("Contract", "Contract", right, "Month-to-month")
    internet = pick("Internet service", "InternetService", left, "Fiber optic")
    phone = pick("Phone service", "PhoneService", right, "Yes")
    payment = pick("Payment method", "PaymentMethod", left, "Electronic check")
    paperless = pick("Paperless billing", "PaperlessBilling", right, "Yes")

    with st.expander("Household details"):
        a, b = st.columns(2)
        gender = pick("Gender", "gender", a)
        senior = pick("Senior citizen", "SeniorCitizen", b, "No")
        partner = pick("Partner", "Partner", a, "No")
        dependents = pick("Dependents", "Dependents", b, "No")

    with st.expander("Phone and internet add-ons"):
        profile = {}
        if phone == "No":
            profile["MultipleLines"] = "No phone service"
            st.caption("Multiple lines: not available without phone service.")
        else:
            profile["MultipleLines"] = pick("Multiple lines", "MultipleLines", st, "No")
        add_ons = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                   "DeviceProtection": "Device protection", "TechSupport": "Tech support",
                   "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}
        if internet == "No":
            st.caption("Internet add-ons are not available without internet service.")
            for col in add_ons:
                profile[col] = "No internet service"
        else:
            cols = st.columns(2)
            for i, (col, label) in enumerate(add_ons.items()):
                profile[col] = pick(label, col, cols[i % 2], "No")

    profile.update({"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
                    "Contract": contract, "InternetService": internet, "PhoneService": phone,
                    "PaymentMethod": payment, "PaperlessBilling": paperless, "gender": gender,
                    "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents})

    if st.button("Predict", type="primary"):
        result, ms = score(bundle, pd.DataFrame([profile]))
        prob = float(result["churn_probability"].iloc[0])
        label = result["prediction"].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Churn probability", f"{prob:.1%}")
        c2.metric("Prediction", label)
        c3.metric("Response time", f"{ms:.0f} ms")
        st.progress(min(max(prob, 0.0), 1.0))
        if confidence_label(prob).startswith("Unsure"):
            st.warning(f"The model is unsure: the probability is between {UNSURE_LOW:.0%} and {UNSURE_HIGH:.0%}. "
                       "Treat this prediction as a weak signal and review the customer manually.")
        elif label == "Will churn":
            st.error("High churn risk: consider a retention offer (for example a longer contract).")
        else:
            st.success("Low churn risk.")


# ------------------------------------------------------------------ tab 2
def tab_batch(bundle):
    st.subheader("Predict many customers from a CSV file")
    st.caption("The file needs the same columns as the sample file. The `customerID` column is optional.")
    st.download_button("Download sample CSV", SAMPLE_CSV.read_bytes(), "sample_customers.csv", "text/csv")
    upload = st.file_uploader("Upload a CSV file", type=["csv"])
    if upload is None:
        st.info("No file yet. Download the sample above and upload it to try the dashboard.")
        return
    try:
        raw = pd.read_csv(upload)
    except Exception:
        st.error("This file could not be read as a CSV. Please upload a valid .csv file.")
        return
    errors, cleaned = validate_upload(raw)
    if errors:
        for message in errors:
            st.error(message)
        return

    problems = row_problems(cleaned)
    good = problems == ""
    if not good.all():
        st.warning(f"{int((~good).sum())} row(s) were skipped because of invalid values.")
        with st.expander("Show skipped rows"):
            st.dataframe(raw.loc[~good].assign(problem=problems[~good]), width="stretch")
    if not good.any():
        st.error("No valid rows left to predict.")
        return

    result, ms = score(bundle, cleaned.loc[good])
    ids = raw.loc[good, "customerID"] if "customerID" in raw.columns else pd.Series(cleaned.loc[good].index, index=result.index)
    output = pd.concat([ids.rename("customerID"), result, cleaned.loc[good, ["Contract", "tenure", "MonthlyCharges"]]], axis=1)
    output = output.sort_values("churn_probability", ascending=False)
    flagged = int((result["prediction"] == "Will churn").sum())

    a, b, c, d = st.columns(4)
    a.metric("Customers scored", f"{len(result):,}")
    b.metric("Predicted to churn", f"{flagged:,}")
    c.metric("Predicted churn rate", f"{flagged / len(result):.1%}")
    d.metric("Response time", f"{ms:.0f} ms")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.hist(result["churn_probability"], bins=10, range=(0, 1), color="#55D9B0", edgecolor="black")
        ax.axvline(0.5, color="red", linestyle="--", label="Decision threshold 0.5")
        ax.set_xlabel("Predicted churn probability")
        ax.set_ylabel("Number of customers")
        ax.set_title("Distribution of churn probability")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.caption("Predicted churners by contract type (number of customers)")
        by_contract = output[output["prediction"] == "Will churn"]["Contract"].value_counts()
        st.bar_chart(by_contract if len(by_contract) else pd.Series({"None predicted": 0}))

    st.markdown("**Customers ranked by churn risk**")
    st.dataframe(output, width="stretch")
    st.download_button("Download predictions (CSV)", output.to_csv(index=False).encode("utf-8"),
                       "churn_predictions.csv", "text/csv")


# ------------------------------------------------------------------ tab 3
def tab_performance():
    st.subheader("How good is the model?")
    metrics = get_metrics()
    if metrics is None:
        st.info("No results found yet. Run `python -m src.train` first.")
        return
    st.caption(f"All numbers are for the churn class on {metrics['n_test']:,} held-out test customers "
               f"(the test set was used once). Training set: {metrics['n_train']:,} customers.")
    table = pd.DataFrame(metrics["models"])[["model", "train_f1", "cv_f1", "accuracy", "precision", "recall", "f1", "roc_auc"]]
    table.columns = ["Model", "Train F1", "Validation F1", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    st.dataframe(table.set_index("Model").style.format("{:.3f}"), width="stretch")

    selected = next(m for m in metrics["models"] if m["model"] == metrics["selected_model"])
    st.success(f"Model used in this app: **{metrics['selected_model']}** (best validation F1).")
    c1, c2 = st.columns(2)
    c1.metric("Recall (target 0.65)", f"{selected['recall']:.3f}", "target met" if metrics["selected_meets_recall_target"] else "below target")
    c2.metric("F1 (target 0.65)", f"{selected['f1']:.3f}", "target met" if metrics["selected_meets_f1_target"] else "below target")
    st.caption(f"Typical response time: {metrics['latency_ms']['single_customer_ms']} ms for one customer, "
               f"{metrics['latency_ms']['batch_1000_ms']} ms for 1,000 customers.")
    for name, title in [("model_comparison.png", "Model comparison"), ("confusion_matrices.png", "Confusion matrices"),
                        ("roc_curves.png", "ROC curves"), ("feature_importance.png", "Most important features")]:
        if (FIGURES_DIR / name).exists():
            st.markdown(f"**{title}**")
            st.image(str(FIGURES_DIR / name))


# ------------------------------------------------------------------ tab 4
def tab_about():
    st.subheader("About this tool")
    st.markdown(
        "- **Intended use:** a student project that ranks telecom customers by churn risk so that "
        "retention work can be planned. It supports a human decision; it does not replace it.\n"
        "- **Training data:** IBM public *Telco Customer Churn* sample (7,043 customers, Apache-2.0 licence).\n"
        "- **Models compared:** Logistic Regression, Decision Tree, Random Forest, and a majority-class baseline.\n"
        "- **Known limits:** one US-style telecom sample; about 27 % of customers churn, so the model "
        "catches many churners (recall) but also flags many loyal customers (precision about 0.5); "
        "probabilities near 50 % are unreliable.\n"
        "- **Do not use** for decisions that affect a real person's access to a service, price or credit. "
        "Predictions can be wrong."
    )


def main():
    st.set_page_config(page_title="Churn Predictor", page_icon="📡", layout="wide")
    st.title("📡 Customer Churn Predictor")
    st.caption("Predicts which telecom customers may cancel. Educational project: predictions can be wrong "
               "and must not be the only basis for a decision about a person.")
    bundle = get_bundle()
    t1, t2, t3, t4 = st.tabs(["Single customer", "Upload CSV", "Model performance", "About"])
    with t1:
        tab_single(bundle)
    with t2:
        tab_batch(bundle)
    with t3:
        tab_performance()
    with t4:
        tab_about()


main()
