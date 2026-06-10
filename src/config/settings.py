"""Single source of truth for paths, weights, thresholds, and keyword lists.

All other modules import from here — no hardcoded numbers or paths elsewhere.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "r4.2"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (INTERIM_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_FILES = {
    "logon": RAW_DIR / "logon.csv",
    "device": RAW_DIR / "device.csv",
    "file": RAW_DIR / "file.csv",
    "email": RAW_DIR / "email.csv",
    "http": RAW_DIR / "http.csv",
}

CHUNK_SIZE = 500_000

OFFICE_START_HOUR = 8
OFFICE_END_HOUR = 18
WEEKEND_DAYS = {5, 6}

ROLLING_WINDOW_DAYS = 30

SENSITIVE_FILE_KEYWORDS = [
    "confidential", "secret", "password", "salary", "payroll",
    "finance", "budget", "ssn", "tax", "credential", "private",
    "proprietary", "internal", "merger", "acquisition", "patent",
]

SUSPICIOUS_KEYWORDS = [
    "resign", "quit", "leave", "competitor", "interview", "offer",
    "headhunter", "recruit", "confidential", "leak", "exfil",
    "wikileaks", "anonymous", "revenge",
]

JOB_SEARCH_DOMAINS = [
    "linkedin.com", "indeed.com", "glassdoor.com", "monster.com",
    "ziprecruiter.com", "careerbuilder.com", "dice.com", "simplyhired.com",
]

CLOUD_STORAGE_DOMAINS = [
    "dropbox.com", "drive.google.com", "onedrive.live.com", "icloud.com",
    "box.com", "mega.nz", "mediafire.com", "wetransfer.com",
]

SUSPICIOUS_DOMAINS = [
    "pastebin.com", "wikileaks.org", "4chan.org", "torproject.org",
    "thepiratebay", "kickass", "darkweb", "anonfiles.com",
]

COMPANY_DOMAIN = "dtaa.com"

ANOMALY_WEIGHT = 0.4
USB_WEIGHT = 0.3
AFTERHOURS_WEIGHT = 0.2
SENSITIVE_FILE_WEIGHT = 0.1

CONTAMINATION = 0.02
N_ESTIMATORS = 300
RANDOM_STATE = 42

LOF_N_NEIGHBORS = 20
LOF_SUBSAMPLE = 30_000
ENSEMBLE_MODE = "max"

THREAT_BINS = [0, 30, 60, 80, 100]
THREAT_LABELS = ["Low", "Medium", "High", "Critical"]

ALERT_THRESHOLD = 80
ALERT_CHANNELS = ["console", "email", "telegram", "desktop"]
ALERT_DB_PATH = PROCESSED_DIR / "alerts.db"
ALERT_LOOKBACK_DAYS = 30
ALERT_MAX_PER_RUN = 50
