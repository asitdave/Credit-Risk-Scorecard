"""Project-wide constants. Everything that changes a number in the report lives here."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RAW_CSV = DATA_RAW / "credit_default.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS_PATH = REPORTS / "metrics.json"
ARTIFACTS = ROOT / "artifacts"

TARGET = "default"
ID_COL = "ID"

# Excluded from every model by policy (see docs/MODEL_GOVERNANCE.md, "Fairness").
PROTECTED = ["SEX", "MARRIAGE", "AGE"]

# Split: 60 / 20 / 20, stratified on the target.
TEST_SIZE = 0.20
VALID_SIZE = 0.20
CV_FOLDS = 5

# Scorecard construction
IV_MIN = 0.02          # drop "useless" characteristics (Siddiqi's rule of thumb)
CORR_MAX = 0.70        # |Pearson| between WoE columns; keep the higher-IV one
VIF_MAX = 5.0
MIN_BIN_FRAC = 0.05    # each coarse class holds >= 5% of the training population
MAX_BINS = 6

# Points scaling: 600 points at good:bad odds of 50:1, odds double every 20 points.
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# Cut-off economics (unit exposure). A good account earns GAIN_GOOD over the horizon,
# a bad account loses LOSS_BAD (≈ LGD x EAD). Ratio 1:5 ~ 12% net margin vs 60% LGD.
GAIN_GOOD = 1.0
LOSS_BAD = 5.0

BOOTSTRAP_N = 1000
