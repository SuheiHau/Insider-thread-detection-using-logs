# LogSentinel — Insider Threat Detection Throught Behavorial Analytics 

An unsupervised machine learning system that detects insider threats by analysing multi-source employee activity logs. Built on the CERT Insider Threat Dataset r4.2.

---

## Overview

Insider threats are employees who misuse their legitimate access to steal data, exfiltrate sensitive files, or sabotage systems. Traditional rule-based systems miss novel behaviours. This project uses anomaly detection to flag users whose behaviour deviates abnormally from their own 30-day personal baseline.

**Primary goal: catch every insider (maximize recall), even at the cost of some false alarms.**

---

## Features

- **Unsupervised anomaly detection** — Isolation Forest + Local Outlier Factor ensemble; no labels required to train
- **Personal baseline deviation** — z-score features relative to each user's own 30-day rolling history
- **Multi-source fusion** — logon, USB device, file access, email, and HTTP activity aggregated per user per day
- **Sequence detection** — rule-based engine that matches ordered multi-step attack patterns (e.g. smash-and-grab, after-hours USB exfil)
- **Risk scoring** — 0–100 score combining ML anomaly score with high-confidence rule boosts
- **SHAP explainability** — per-alert feature attribution so analysts know exactly why a user was flagged
- **Alerting** — dispatches to console, email, Telegram, and desktop when risk score exceeds threshold
- **Dashboard** — Flask web UI for browsing alerts and user risk profiles
- **Evaluation suite** — ROC-AUC, PR-AUC, Precision/Recall@K, user-level recall

---

## Project Structure

```
├── train.py                  # End-to-end training pipeline
├── evaluate.py               # Scoring against CERT ground-truth labels
├── alert.py                  # Alert dispatch entry point
├── simulate.py               # Streaming simulation
├── requirements.txt
│
├── src/
│   ├── config/settings.py    # All hyperparameters, paths, keyword lists
│   ├── preprocessing/        # CSV loading and cleaning
│   ├── feature_engineering/  # Per-source aggregation, z-score baselines
│   ├── detection/model.py    # IsolationForest + LOF ensemble
│   ├── scoring/scorer.py     # 0-100 risk score with rule boosts
│   ├── sequences/            # Temporal attack-pattern detector
│   ├── evaluation/           # Metrics (ROC-AUC, PR-AUC, Top-N, user-level)
│   ├── explainability/       # SHAP feature attribution
│   ├── alerting/             # Multi-channel alert dispatcher
│   ├── ai_agent/             # LLM-assisted explanation layer
│   └── streaming/            # Real-time simulation utilities
│
├── dashboard/                # Flask web dashboard
├── tests/                    # Unit tests for all modules
├── reports/                  # Evaluation outputs (CSV + JSON)
└── data/
    └── r4.2/                 # Place CERT dataset here (see Data Setup)
```

---

## Data Setup

The CERT r4.2 dataset is not included (CMU copyright). Download it separately:

1. Go to [https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247)
2. Download `r4.2.tar.bz2` and `answers.tar.bz2`
3. Extract so the structure looks like:

```
data/r4.2/
├── logon.csv
├── device.csv
├── file.csv
├── email.csv
├── http.csv
├── psychometric.csv
├── LDAP/
└── answers/
    ├── r4.2-1/
    ├── r4.2-2/
    └── r4.2-3/
```

---

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Train the model

```bash
python train.py
```

Reads raw CSVs, engineers features, trains the IF+LOF ensemble, scores all user-days, and writes `data/processed/results.parquet`.

### 2. Evaluate against ground truth

```bash
python evaluate.py
```

Requires the `answers/` folder. Computes ROC-AUC, PR-AUC, Top-N, and user-level recall. Writes reports to `reports/`.

### 3. Run alerts

```bash
python alert.py
```

Dispatches alerts for any user-day with `risk_score >= 80`.

### 4. Launch dashboard

```bash
python dashboard/app.py
```

Opens a web UI at `http://localhost:5000`.

---

## How It Works

### Feature Engineering

Raw events are aggregated to one row per **user per day**. Key features include:

| Feature | Source |
|---|---|
| `logon_count_deviation` | z-score vs user's 30-day logon baseline |
| `usb_insertions_deviation` | z-score vs user's 30-day USB baseline |
| `file_access_deviation` | z-score vs user's 30-day file access baseline |
| `email_count_deviation` | z-score vs user's 30-day email baseline |
| `sensitive_file_count` | files matching keywords (salary, patent, merger, ...) |
| `external_email_count` | emails sent outside `dtaa.com` |
| `job_search_visits` | visits to LinkedIn, Indeed, Glassdoor, ... |
| `cloud_storage_visits` | visits to Dropbox, Drive, OneDrive, ... |
| `usb_after_hours` | USB connects outside 08:00–18:00 weekdays |

### Detection Model

- **Isolation Forest** (300 trees, contamination=2%) — detects users anomalous relative to the global population
- **LOF** (k=20 neighbours) — detects users anomalous relative to their peer group
- Scores are min-max normalized to [0, 1] and combined via **element-wise max** (flags if either model is alarmed)

### Risk Score (0–100)

```
risk = (ensemble_anomaly_score × 100)
     + 20  if USB insertion today
     + 15  if USB after hours
     + 10  if sensitive file accessed
     + up to 25 from sequence detection
```

Clipped to 100. Threshold 80+ triggers alerts.

### Sequence Patterns

| Pattern | Description | Severity Boost |
|---|---|---|
| `off_hours_usb_exfil` | After-hours USB → file within 30 min | +4 |
| `sensitive_then_disconnect` | Sensitive file → USB disconnect within 10 min | +20 |
| `after_hours_logon_sensitive` | After-hours logon → sensitive file within 30 min | +12 |
| `logon_sensitive_logoff` | Logon → sensitive file → logoff within 20 min | +18 |
| `rapid_sensitive_burst` | 3 sensitive files within 5 min | +15 |

---

## Evaluation Metrics

| Metric | Why |
|---|---|
| **PR-AUC** | Primary — handles heavy class imbalance |
| **ROC-AUC** | Ranking quality sanity check |
| **Recall@K** | Top-K alerts operational view (SOC budget) |
| **User-level recall** | Primary business question: did we catch the insider? |

---

## Configuration

All parameters live in [`src/config/settings.py`](src/config/settings.py). No hardcoded values anywhere else.

Key settings:

```python
CONTAMINATION = 0.02        # Assumed fraction of outliers
ROLLING_WINDOW_DAYS = 30    # Personal baseline window
ALERT_THRESHOLD = 80        # Risk score cutoff for alerting
ENSEMBLE_MODE = "max"       # "max" (recall) or "mean" (balanced)
N_ESTIMATORS = 300          # Isolation Forest trees
```

---

## Dataset

**CERT Insider Threat Dataset r4.2**
Carnegie Mellon University — Software Engineering Institute
[https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247)
