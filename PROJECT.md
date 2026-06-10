# AI-Based Insider Threat Detection System

**Behavioral Analytics + Isolation Forest on the CERT r4.2 Dataset**

This document is the single source of truth for the project. It defines the
goal, scope, architecture, folder layout, and build order. Keep it updated as
the project evolves.

---

## 1. Objective

Build an AI-powered cybersecurity system that detects insider threats by
learning each employee's normal behavior and flagging deviations from it.

The system analyzes five categories of employee activity:

- Login behavior (timing, frequency, session length)
- File access (volume, sensitivity, timing)
- USB / removable-device activity
- Email communication (external recipients, attachments)
- Web browsing behavior (risky sites, job-search sites, cloud storage)

The core machine learning model is **Isolation Forest**, an unsupervised
anomaly detector. The system produces a per-user risk score and generates
explained alerts for administrators.

---

## 2. Problem Statement

Organizations face serious risk from insider threats: data theft,
unauthorized access, credential misuse, and data exfiltration. Traditional
rule-based security tools detect only *known* attack patterns and miss
unknown threats and subtle behavioral anomalies.

This project addresses that gap with a **hybrid approach**:

- A **rule engine** catches known, well-defined bad patterns.
- An **Isolation Forest** catches unknown anomalies — behavior that simply
  does not match the user's history.
- A **risk scoring engine** combines both into a single severity score.
- An **AI agent** explains each alert in plain language.

---

## 3. Core Design Principles

These decisions are fixed and should guide all implementation.

1. **Train on normal behavior only.** The Isolation Forest is fit exclusively
   on users with no malicious label. Malicious users are used only at
   evaluation time. This simulates a real deployed system that has never seen
   the attack before.

2. **One row per user per day.** Raw CERT logs are per-event. The model
   consumes *daily behavioral profiles* — each row is one employee's full
   day of activity. This is the most important transformation in the project.

3. **Shrink before you merge.** `http.csv` is ~28 million rows. Never hold all
   raw logs in memory at once. Each source is aggregated to daily counts
   first; only the small daily summaries are merged.

4. **Baseline-relative features beat raw counts.** A feature like
   "logins today vs this user's 30-day average" is far more powerful than
   "logins today". Deviation from personal baseline is the real signal.

5. **Config in one place.** All paths, weights, thresholds, and
   hyperparameters live in `src/config/settings.py`. No hardcoded numbers
   scattered across modules.

6. **Optimize for Recall.** Missing a real insider is far more costly than a
   false alarm. Evaluation prioritizes Recall, then F1.

---

## 4. Dataset

**CERT Insider Threat Dataset r4.2.** Raw files (already obtained):

| File | Contents | Feeds |
|---|---|---|
| `logon.csv` | Logon / logoff events | Login behavior features |
| `device.csv` | USB connect / disconnect | USB activity features |
| `file.csv` | File access and copy events | File access features |
| `email.csv` | Emails sent (recipients, size, attachments) | Email exfiltration features |
| `http.csv` | Web browsing history (largest file) | Web browsing features |
| `LDAP/` | Monthly employee org snapshots | Peer-group context |
| `psychometric.csv` | Per-employee personality scores | Optional extra features |

**Ground-truth labels** (the `answers/` folder) ship as a separate download
from the CERT dataset page. They are required only for `evaluate.py` and are
never used during training.

---

## 5. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Machine Learning | scikit-learn (Isolation Forest, LOF) |
| Data processing | pandas, NumPy |
| Model explainability | SHAP |
| Backend | Flask |
| Dashboard | Custom HTML / CSS / JavaScript (Chart.js) served by Flask |
| Database | SQLite |
| AI agent | OpenRouter / OpenAI API |
| Model storage | joblib |
| Alerts | Email / Telegram / desktop notification |
| Testing | pytest |

> Note: the dashboard is a custom Flask-served frontend, not Streamlit. This
> matches the dark SIEM design mockup chosen for the project.

---

## 6. System Architecture

```text
                    CERT r4.2 raw logs
                            |
                  [ preprocessing ]
              load (chunked) + clean + time features
                            |
                [ feature engineering ]
            aggregate to one profile per user per day
                            |
                 [ behavioral profiling ]
           add baseline-deviation features per user
                            |
              +-------------+-------------+
              |                           |
       [ rule engine ]          [ Isolation Forest ]
      known bad patterns        unknown anomalies
              |                           |
              +-------------+-------------+
                            |
                  [ risk scoring engine ]
        combine signals -> 0-100 score -> threat level
                            |
              +-------------+-------------+
              |                           |
      [ AI agent ]                 [ alert engine ]
   explain the alert            email / telegram / log
              |                           |
              +-------------+-------------+
                            |
              [ Flask dashboard + SQLite ]
            metrics, charts, user table, timeline
                            |
                    [ evaluation ]
            Precision / Recall / F1 / ROC-AUC
```

---

## 7. Risk Scoring

The final risk score is a weighted blend, producing a 0-100 number.
Weights live in `src/config/settings.py` and are tunable.

```text
Risk score = 40% anomaly score
           + 30% USB misuse
           + 20% off-hours activity
           + 10% sensitive file access
```

| Score | Threat level |
|---|---|
| 0 - 30 | Low |
| 31 - 60 | Medium |
| 61 - 80 | High |
| 81 - 100 | Critical |

---

## 8. Folder Structure

```text
insider-threat-detection/
|
├── data/
│   ├── r4.2/        untouched CERT csv files
│   ├── interim/         cleaned, time-enriched logs
│   └── processed/       daily user profiles (model input)
├── models/             saved .joblib model + scaler
├── notebooks/          exploration and EDA only
├── reports/            figures, metrics, evaluation output
│
├── src/
│   ├── __init__.py
│   ├── config/             paths, weights, thresholds
│   ├── preprocessing/      load + clean raw logs
│   ├── feature_engineering/ build daily user profiles
│   ├── detection/          isolation forest + LOF ensemble
│   ├── scoring/            risk score + threat levels
│   ├── evaluation/         labels loader + precision/recall/F1/ROC-AUC
│   ├── explainability/     SHAP feature attribution
│   ├── sequences/          declarative suspicious-pattern detector
│   ├── streaming/          day-by-day simulator (CLI + SSE)
│   ├── alerting/           console / email / telegram / desktop alerts + SQLite log
│   ├── ai_agent/           OpenRouter LLM alert explanation (SHAP-aware)
│   └── utils/              .env loader, io helpers
│
├── dashboard/          Flask app
│   ├── app.py
│   ├── templates/      index.html
│   └── static/         style.css, dashboard.js
│
├── tests/              pytest unit tests (45 tests)
├── train.py            trains IF + LOF + sequences end-to-end
├── evaluate.py         scores the model against labels
├── alert.py            scan results, dispatch through channels, dedup via SQLite
├── simulate.py         CLI: day-by-day replay of scored results
├── requirements.txt
├── .gitignore          ignores data/ and models/
├── .env                API keys (never committed)
├── .env.example        documented env-var template
└── README.md
```

---

## 9. Module Responsibilities

| Module | Job | Status |
|---|---|---|
| `config/` | All paths, weights, thresholds in one place | Done |
| `preprocessing/` | Load CERT csvs (http chunked), clean, add time features | Done |
| `feature_engineering/` | Aggregate logs into daily per-user profiles | Done |
| `detection/` | Train Isolation Forest on normal data; score everyone | Done |
| `scoring/` | Blend signals into a 0-100 risk score and threat level | Done |
| `ai_agent/` | Send flagged user's features to an LLM for explanation | Done (OpenRouter + heuristic fallback) |
| `evaluation/` | Precision / Recall / F1 / ROC-AUC + Top-N + per-user rollup | Done |
| `alerting/` | Deliver alerts via console / email / telegram / desktop, with SQLite dedup | Done |
| `dashboard/` | Flask app: metrics, charts, user table, timeline | Done |
| `tests/` | pytest checks on each module's output | Done (45 tests) |
| `explainability/` | SHAP feature attribution for the IF; `/api/user/<id>/shap` | Done |
| `sequences/` | Rule-based scanner for suspicious action chains; folds into risk score | Done |
| `streaming/` | Day-by-day simulator; `/api/simulate/stream` SSE + `simulate.py` CLI | Done |

---

## 10. Build Order

Build and verify one module before starting the next.

1. **Preprocessing** — load and clean raw logs. *(done)*
2. **Feature engineering** — daily user profiles. *(done)*
3. **Behavioral profiling** — baseline-deviation features. *(done)*
4. **Detection** — Isolation Forest, trained on normal users only. *(done)*
5. **Scoring** — risk score and threat levels. *(done)*
6. **Evaluation** — Precision / Recall / F1 / ROC-AUC against labels. *(done — ROC-AUC 0.856, user-level recall **1.000** (72/72) after LOF ensemble; trained on normals only per design principle #1)*
7. **Dashboard wiring** — connect Flask to real model output. *(done)*
8. **AI agent** — alert explanations. *(done — OpenRouter, with heuristic fallback)*
9. **Alerting** — delivery channels. *(done — console/email/telegram/desktop, SQLite dedup, `/api/alerts`)*
10. **Enhancements** — *(done)*
    - 10a **SHAP explanations** — done. Per-alert feature attribution via `shap.TreeExplainer` on the IF; exposed at `/api/user/<id>/shap`, rendered as a horizontal bar chart in the dashboard detail card, and injected into the LLM prompt so the AI agent cites which features the model weighted.
    - 10b **LOF ensemble** — done. `LocalOutlierFactor` (k=20, fit on a 30k-row sample of normals) combined with Isolation Forest via element-wise max of normalized scores. **User recall 1.000 (72/72), Precision@50 jumped 5x (0.02 → 0.10)** vs IF alone. Per-component scores (`iforest_score`, `lof_score`) now in `results.parquet`.
    - 10c **Sequence detection** — done. Rule-based scanner walks per-user event streams for 5 declarative patterns (off-hours USB→file, sensitive→disconnect, after-hours logon→sensitive, smash-and-grab logon→sensitive→logoff, rapid sensitive burst). Matches are deduped per (user, day, pattern), summed into `sequence_severity`, capped at +25 in the risk score, and exposed at `/api/user/<id>/sequences`. **Sequences fire on malicious users at 45× the base rate** (51/72 malicious users have matches); day-level recall at strict thresholds (t≥70) lifted 13-15%.
    - 10d **Real-time simulation** — done. `Simulator.replay(start, end, delay_seconds)` is a generator over scored results that emits one `Tick` per calendar day with threat counts, sequence matches, and top-N alerts. `simulate.py` CLI surfaces it with colored output, `--from`/`--to` date filters, `--skip-quiet`, and `--delay` for live-pace playback.
    - 10e **SIEM alert console** — done. Three new dashboard panels: "Recent Dispatched Alerts" (live from `/api/alerts`), "Top-Risk User-Days" (clickable rows that pivot the detail card), and "Live Replay Console" — Server-Sent Events stream at `/api/simulate/stream` consumed via `EventSource` in the browser. Operator picks a window + delay + skip-quiet, hits Start, and watches the SIEM react day-by-day with color-coded crit/high counts on a green-on-black tape.

---

## 11. Planned Enhancements

All five enhancements originally listed here have been built — see step 10
sub-bullets above for the implementation notes and measured impact.

- ~~**SHAP explanations**~~ — done (10a).
- ~~**LOF ensemble**~~ — done (10b).
- ~~**Sequence detection**~~ — done (10c).
- ~~**Real-time simulation**~~ — done (10d).
- ~~**SIEM-style alert console**~~ — done (10e).

Possible future work (NOT in scope):
- One-Class SVM as a third ensemble member.
- Peer-group anomaly via LDAP role / department clustering.
- Server-Sent Events for the *alert log* (currently the SSE stream is only
  for the simulator).
- SQLite-backed long-term audit log for every dashboard query.
- Production deployment (Docker / auth / TLS).

---

## 12. Evaluation Metrics

Because CERT r4.2 has ground-truth labels, the model is evaluated with:

- **Recall** (primary) — fraction of real insiders caught.
- **Precision** — fraction of alerts that are genuine threats.
- **F1-score** — balance of the two.
- **ROC-AUC** — overall ranking quality of the anomaly scores.

A missed insider is the costly error, so Recall is optimized first.