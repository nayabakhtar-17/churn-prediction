# AI-Powered Customer Churn Prediction System

**Course:** CS-451 Artificial Intelligence, IIUI (Fall 2026) | **Track:** B - Product Development
**Team:**  
Team Lead: Nayab Akhtar 4529/FOC/BSSE/F22 
member 2: Malaika Khan Baloch 4498/FOC/BSSE/F22
member 3: Abeera Ashfaq 4227-fBas-bsse-f21

A Streamlit dashboard that predicts which telecom customers may cancel their service, so a business can plan
retention work. Users can enter one customer or upload a CSV, and see the predicted class, the churn probability,
and summary charts.

**Live demo:** https://churn-prediction-2e5wtxb8whhnfrsw5pcbnu.streamlit.app/
**Demo video:** https://drive.google.com/file/d/136HV7s1MmesFGQ-3sxHKsr--MxuMAN4Y/view?usp=drivesdk

## Quick start (Windows Command Prompt)

```bat
git clone https://github.com/nayabakhtar-17/churn-prediction
cd churn-prediction
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
streamlit run app/app.py
```

The app opens at http://localhost:8501. `python -m src.train` (about 1 minute) re-creates the model and every file in `reports/`.

## What is in this repository

| Path | Purpose |
|---|---|
| `src/` | data cleaning, preprocessing pipeline, training, evaluation, prediction |
| `app/app.py` | the Streamlit application |
| `notebooks/01_eda_and_experiments.ipynb` | EDA, experiments, error analysis (runs top to bottom, seed 42) |
| `data/` | dataset, its README (source, licence) and a sample CSV for the demo |
| `models/churn_model.joblib` | the saved model; the app loads it instead of re-training |
| `reports/` | metrics, figures, error analysis, per-group results, weekly log |
| `tests/` | automated checks: `python -m pytest -q` |

## Method in short

1. Stratified 80:20 train/test split (seed 42). Preprocessing (median imputation, scaling, one-hot encoding) is inside the pipeline, so it is learned from training rows only (no leakage).
2. Baseline: majority-class classifier. Models: Logistic Regression, Decision Tree, Random Forest.
3. Tuning with 5-fold stratified cross-validation on the training set, scored by F1 of the churn class. The model is chosen by validation F1.
4. The test set is used once for the final numbers.

## Results (churn class, test set)

Churn Studio is a functional machine-learning prototype that connects a customer churn classifier, a total-charge regression model and an interactive Streamlit interface. The supplied project implements preprocessing pipelines, cross-validation-based model selection and held-out evaluation. Its reported classification test accuracy is approximately 79.5–79.8%, while the Decision Tree has higher recall and F1-score than Logistic Regression. The regression notebook reports R² = 0.9005 and MAE = $571.09.


## Model summary (SOP-9.5)

- **Intended use:** ranking customers by churn risk to support, not replace, a human retention decision.
- **Training data:** IBM Telco Customer Churn sample (see `data/README.md`).
- **Metrics:** accuracy, precision, recall, F1 and ROC-AUC; recall and F1 of the churn class matter most because only about 27 % of customers churn.
- **Known limits:** one dataset from one company; many loyal customers are flagged (precision about 0.5); probabilities between 0.40 and 0.60 are marked "unsure"; some groups (for example senior citizens) are flagged more often than they actually churn (see `reports/group_metrics.csv`). Not for decisions about a real person.

## Reproducibility

Seed 42 everywhere (`src/config.py`). Versions are pinned in `requirements.txt`. If the saved model was made with a different scikit-learn version the app trains it again automatically.

## AI-use statement (SOP-9.7)
AI-use disclosure : Generative AI was used to assist with organizing and drafting this report from the supplied project archive and assignment requirements. The team must review the report, verify every technical statement against its code and experiment outputs, add missing experimental and user-testing evidence, and ensure that every team member can explain the submitted work. AI assistance did not replace the team's responsibility for the implementation, evaluation or final verification.


## Licence and attribution

Code: for coursework use. Dataset: IBM, Apache-2.0.
