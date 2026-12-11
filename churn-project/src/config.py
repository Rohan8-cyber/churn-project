"""Central paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DB_PATH = DATA_DIR / "telco.db"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42

# Risk tiers are defined on the *calibrated* churn probability.
HIGH_RISK_THRESHOLD = 0.50
MEDIUM_RISK_THRESHOLD = 0.25

# Default business assumptions (editable in the dashboard sidebar).
DEFAULT_SAVE_RATE = 0.25      # share of would-be churners a retention offer actually keeps
DEFAULT_OFFER_COST = 50.0     # cost (USD) of contacting + incentivising one customer
