"""Project-wide constants: paths, random seed and column groups."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42      # one seed used everywhere (SOP-7.7)
TEST_SIZE = 0.2        # 80:20 stratified split, as in the proposal
CV_FOLDS = 5           # validation = 5-fold stratified CV on the training part only

TARGET = "Churn"
ID_COL = "customerID"  # never used as a feature (privacy + no information)

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL

# Proposal targets (churn class, test set). They are goals, not guarantees.
TARGET_F1 = 0.65
TARGET_RECALL = 0.65

# Predictions with a churn probability in this band are shown as "unsure".
UNSURE_LOW, UNSURE_HIGH = 0.40, 0.60
DECISION_THRESHOLD = 0.50
MAX_UPLOAD_ROWS = 20000
