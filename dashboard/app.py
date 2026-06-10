"""Flask dashboard for the insider-threat detector.

Reads data/processed/results.parquet (per-day risk scores) and
data/processed/daily_profiles.parquet (per-day raw features), serves a
dark SIEM-style UI plus a small JSON API the frontend hits with fetch().

Run from project root:
    .venv/Scripts/python.exe -m dashboard.app
Then open http://127.0.0.1:5000/
"""
from __future__ import annotations

from functools import lru_cache

import json
from datetime import date

import pandas as pd
from flask import Flask, Response, abort, jsonify, render_template, request, stream_with_context

from src.ai_agent.explainer import AlertExplainer, explain_user_heuristic
from src.alerting.log import AlertLog
from src.config import settings
from src.explainability.shap_explainer import get_explainer
from src.streaming.simulator import Simulator

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)


@lru_cache(maxsize=1)
def _results() -> pd.DataFrame:
    path = settings.PROCESSED_DIR / "results.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run train.py first to generate results."
        )
    df = pd.read_parquet(path)
    df["day"] = pd.to_datetime(df["day"])
    df["threat_level"] = df["threat_level"].astype(str)
    return df


@lru_cache(maxsize=1)
def _profiles() -> pd.DataFrame:
    path = settings.PROCESSED_DIR / "daily_profiles.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run train.py first.")
    df = pd.read_parquet(path)
    df["day"] = pd.to_datetime(df["day"])
    return df


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/summary")
def api_summary():
    df = _results()
    counts = df["threat_level"].value_counts().to_dict()
    top_user_risk = (
        df.groupby("user")["risk_score"].mean().max()
        if len(df) else 0.0
    )
    return jsonify({
        "total_user_days": int(len(df)),
        "unique_users": int(df["user"].nunique()),
        "date_min": df["day"].min().strftime("%Y-%m-%d"),
        "date_max": df["day"].max().strftime("%Y-%m-%d"),
        "threat_counts": {
            "Critical": int(counts.get("Critical", 0)),
            "High": int(counts.get("High", 0)),
            "Medium": int(counts.get("Medium", 0)),
            "Low": int(counts.get("Low", 0)),
        },
        "alerts_high_or_critical": int(
            counts.get("Critical", 0) + counts.get("High", 0)
        ),
        "top_user_avg_risk": round(float(top_user_risk), 1),
    })


@app.route("/api/timeline")
def api_timeline():
    """Per-day count of High+Critical alerts for the line chart."""
    df = _results()
    alerts = df[df["threat_level"].isin(["High", "Critical"])]
    daily = (
        alerts.groupby("day")
        .size()
        .reset_index(name="alerts")
        .sort_values("day")
    )
    return jsonify({
        "labels": daily["day"].dt.strftime("%Y-%m-%d").tolist(),
        "alerts": daily["alerts"].astype(int).tolist(),
    })


@app.route("/api/users")
def api_users():
    """Per-user roll-up: avg risk, max risk, dominant threat level, day count."""
    df = _results()
    grouped = df.groupby("user").agg(
        avg_risk=("risk_score", "mean"),
        max_risk=("risk_score", "max"),
        days=("day", "count"),
        critical_days=("threat_level", lambda s: int((s == "Critical").sum())),
        high_days=("threat_level", lambda s: int((s == "High").sum())),
    ).reset_index()
    grouped["worst_level"] = grouped.apply(_worst_level, axis=1)
    grouped = grouped.sort_values("avg_risk", ascending=False).head(100)
    grouped["avg_risk"] = grouped["avg_risk"].round(1)
    grouped["max_risk"] = grouped["max_risk"].round(1)
    return jsonify(grouped.to_dict(orient="records"))


def _worst_level(row) -> str:
    if row["critical_days"] > 0:
        return "Critical"
    if row["high_days"] > 0:
        return "High"
    if row["max_risk"] >= 30:
        return "Medium"
    return "Low"


@app.route("/api/user/<user_id>")
def api_user_detail(user_id: str):
    """Full per-day timeline + raw features for one user (drill-down view)."""
    results = _results()
    profiles = _profiles()
    user_results = results[results["user"] == user_id]
    if user_results.empty:
        abort(404, description=f"user {user_id} not found")

    user_profiles = profiles[profiles["user"] == user_id]
    merged = user_results.merge(
        user_profiles,
        on=["user", "day"],
        how="left",
    ).sort_values("day")

    feature_cols = [
        "logon_count", "usb_insertions", "usb_after_hours",
        "file_access_count", "sensitive_file_count",
        "after_hours_file_count", "emails_sent", "external_email_count",
        "suspicious_keyword_count", "job_search_visits",
        "cloud_storage_visits", "suspicious_site_visits",
    ]
    feature_cols = [c for c in feature_cols if c in merged.columns]

    return jsonify({
        "user": user_id,
        "summary": {
            "avg_risk": round(float(user_results["risk_score"].mean()), 1),
            "max_risk": round(float(user_results["risk_score"].max()), 1),
            "days": int(len(user_results)),
            "critical_days": int((user_results["threat_level"] == "Critical").sum()),
            "high_days": int((user_results["threat_level"] == "High").sum()),
        },
        "timeline": [
            {
                "day": d.strftime("%Y-%m-%d"),
                "risk_score": round(float(r), 1),
                "anomaly_score": round(float(a), 3),
                "threat_level": str(t),
                "features": {c: float(merged.iloc[i][c] or 0) for c in feature_cols},
            }
            for i, (d, r, a, t) in enumerate(
                zip(
                    merged["day"],
                    merged["risk_score"],
                    merged["anomaly_score"],
                    merged["threat_level"],
                )
            )
        ],
    })


@app.route("/api/user/<user_id>/explanation")
def api_user_explanation(user_id: str):
    """Heuristic structured explanation (offline, no API). Always available."""
    try:
        payload = explain_user_heuristic(_results(), _profiles(), user_id)
    except ValueError:
        abort(404, description=f"user {user_id} not found")
    payload["user"] = user_id
    payload["mode"] = "heuristic"
    return jsonify(payload)


@app.route("/api/explain/<user>")
def api_explain(user: str):
    """LLM explanation via OpenRouter — STEP 8 endpoint. Uses worst-risk day."""
    profiles = _profiles()
    results = _results()
    user_results = results[results["user"] == user].sort_values(
        "risk_score", ascending=False
    ).head(1)
    if user_results.empty:
        return jsonify({"error": f"User {user} not found"}), 404

    worst_day = user_results.iloc[0]["day"]
    user_profiles = profiles[
        (profiles["user"] == user) & (profiles["day"] == worst_day)
    ]
    if user_profiles.empty:
        return jsonify({"error": f"No profile for {user} on {worst_day}"}), 404

    profile = user_profiles.iloc[0].to_dict()
    risk_score = float(user_results.iloc[0]["risk_score"])
    threat_level = str(user_results.iloc[0]["threat_level"])

    shap_attributions: list[dict] = []
    try:
        shap_exp = get_explainer()
        worst = shap_exp.worst_day(results, profiles, user)
        shap_attributions = [a.to_dict() for a in shap_exp.top_features(worst, 0, 5)]
    except Exception:
        pass  # SHAP enrichment is best-effort; never block the LLM call

    try:
        explainer = AlertExplainer()
        explanation = explainer.explain(
            user, profile, risk_score, threat_level,
            shap_top_features=shap_attributions,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "user": user,
        "risk_score": risk_score,
        "threat_level": threat_level,
        "explanation": explanation,
    })


@app.route("/api/user/<user_id>/sequences")
def api_user_sequences(user_id: str):
    """Suspicious action sequences matched for this user (newest first)."""
    seq_path = settings.PROCESSED_DIR / "sequences.parquet"
    if not seq_path.exists():
        return jsonify({"user": user_id, "matches": []})
    seq = pd.read_parquet(seq_path)
    user_seq = seq[seq["user"] == user_id].copy()
    if user_seq.empty:
        return jsonify({"user": user_id, "matches": []})
    user_seq = user_seq.sort_values("window_end", ascending=False).head(50)
    matches = [
        {
            "pattern": str(row["pattern"]),
            "severity_boost": int(row["severity_boost"]),
            "window_start": pd.Timestamp(row["window_start"]).strftime("%Y-%m-%d %H:%M:%S"),
            "window_end": pd.Timestamp(row["window_end"]).strftime("%Y-%m-%d %H:%M:%S"),
            "pc": str(row["pc"] or ""),
            "events": list(row["events"]) if row["events"] is not None else [],
        }
        for _, row in user_seq.iterrows()
    ]
    return jsonify({
        "user": user_id,
        "total": int((seq["user"] == user_id).sum()),
        "matches": matches,
    })


@app.route("/api/user/<user_id>/shap")
def api_user_shap(user_id: str):
    """SHAP feature attribution for the user's single highest-risk day."""
    try:
        explainer = get_explainer()
        worst_profile = explainer.worst_day(_results(), _profiles(), user_id)
        attributions = explainer.top_features(worst_profile, row_index=0, top_n=8)
    except ValueError as e:
        abort(404, description=str(e))

    return jsonify({
        "user": user_id,
        "day": worst_profile.iloc[0]["day"].strftime("%Y-%m-%d"),
        "attributions": [a.to_dict() for a in attributions],
    })


@app.route("/api/alerts")
def api_alerts():
    """Recent delivered alerts (most recent first). Empty list if log is empty."""
    log = AlertLog()
    return jsonify({
        "total": log.count(),
        "recent": log.recent(limit=100),
    })


@app.route("/api/recent_critical")
def api_recent_critical():
    """Top-N highest-risk user-days across the full dataset (for SIEM feed)."""
    limit = int(request.args.get("limit", "30"))
    df = _results()
    top = df.sort_values("risk_score", ascending=False).head(limit)
    return jsonify([
        {
            "user":         str(r["user"]),
            "day":          r["day"].strftime("%Y-%m-%d"),
            "risk_score":   round(float(r["risk_score"]), 1),
            "threat_level": str(r["threat_level"]),
        }
        for _, r in top.iterrows()
    ])


@app.route("/api/simulate/stream")
def api_simulate_stream():
    """Server-Sent Events stream of day-by-day simulation ticks.

    Query params:
      from=YYYY-MM-DD   start date (default: dataset start)
      to=YYYY-MM-DD     end date (default: dataset end)
      delay=FLOAT       seconds between ticks (default 0.2)
      skip_quiet=0|1    skip days with no High/Critical alerts (default 0)
    """
    start = request.args.get("from")
    end = request.args.get("to")
    delay = float(request.args.get("delay", "0.2"))
    skip_quiet = request.args.get("skip_quiet", "0") == "1"

    start_d = date.fromisoformat(start) if start else None
    end_d = date.fromisoformat(end) if end else None

    def event_stream():
        sim = Simulator()
        for tick in sim.replay(start_d, end_d,
                               delay_seconds=delay,
                               skip_quiet_days=skip_quiet):
            yield f"data: {json.dumps(tick.to_dict())}\n\n"
        yield "event: done\ndata: {}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
