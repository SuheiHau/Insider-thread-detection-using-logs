"""LLM-powered insider-threat alert explainer (OpenRouter).

Per STEP 8 spec. Class-based API:
    explainer = AlertExplainer()
    text = explainer.explain(user_id, profile_dict, risk_score, threat_level)

A heuristic explainer is kept as a graceful fallback so the dashboard never
shows an empty pane if the API is unreachable.
"""
from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "baidu/cobuddy:free")


class AlertExplainer:
    """Generate plain-language explanations of why a user was flagged.

    Free model availability on OpenRouter changes constantly (the catalog
    rotates and shared upstream quotas get rate-limited). As of 2026-05 the
    following were available; override with OPENROUTER_MODEL in .env if any
    starts returning 404 or 429:

      - baidu/cobuddy:free                       (default, currently responsive)
      - qwen/qwen3-next-80b-a3b-instruct:free
      - google/gemma-4-26b-a4b-it:free
      - google/gemma-4-31b-it:free
      - deepseek/deepseek-v4-flash:free
      - openai/gpt-4o-mini                       (paid, higher quality)
    """

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.api_key = OPENROUTER_API_KEY
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found. Add it to .env at project root."
            )

    def explain(
        self,
        user_id: str,
        daily_profile: dict[str, Any],
        risk_score: float,
        threat_level: str,
        shap_top_features: list[dict[str, Any]] | None = None,
    ) -> str:
        """Return a 2-3 sentence plain-English explanation of the alert."""
        features_text = self._format_features(daily_profile)

        shap_block = ""
        if shap_top_features:
            shap_lines = [
                f"  - {a['feature']}: value={a['value']}, "
                f"SHAP={a['shap_value']:+.3f} ({a['direction']})"
                for a in shap_top_features[:5]
            ]
            shap_block = (
                "\nMODEL ATTRIBUTION (SHAP — which features the model weighted):\n"
                + "\n".join(shap_lines) + "\n"
            )

        prompt = (
            "You are a cybersecurity analyst reviewing an insider threat "
            "detection alert.\n\n"
            f"USER: {user_id}\n"
            f"RISK SCORE: {risk_score:.1f}/100\n"
            f"THREAT LEVEL: {threat_level}\n\n"
            "BEHAVIORAL FEATURES (observed values):\n"
            f"{features_text}\n"
            f"{shap_block}\n"
            "Provide a brief (2-3 sentences) plain-English explanation of:\n"
            "1. The top 2-3 signals that drove the high risk score (use SHAP if provided)\n"
            "2. What makes this behavior unusual\n"
            "3. One concrete recommended security action\n\n"
            "Keep it factual, non-accusatory, and suitable for a security team "
            "to act on."
        )

        try:
            response = requests.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "insider-threat-detection",
                },
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 200,
                    "temperature": 0.7,
                    "top_p": 0.9,
                },
                timeout=30,
                stream=False,
            )
            response.raise_for_status()
            result = response.json()

            if "choices" in result and len(result["choices"]) > 0:
                msg = result["choices"][0].get("message", {}) or {}
                content = (msg.get("content") or "").strip()
                if content:
                    return content
                # Some reasoning models emit the answer in `reasoning` instead.
                reasoning = (msg.get("reasoning") or "").strip()
                if reasoning:
                    return reasoning
                finish = result["choices"][0].get("finish_reason", "?")
                return (
                    f"No explanation generated (finish_reason={finish}). "
                    "Try increasing max_tokens or switching OPENROUTER_MODEL."
                )
            else:
                return f"Unexpected response: {result}"

        except requests.exceptions.Timeout:
            return (
                "OpenRouter request timed out. The service may be overloaded. "
                "Try again in a moment."
            )
        except requests.exceptions.ConnectionError as e:
            return f"Connection error: {e}"
        except requests.exceptions.HTTPError as e:
            try:
                err_detail = e.response.json()
                return (
                    "API error: "
                    f"{err_detail.get('error', {}).get('message', str(e))}"
                )
            except Exception:
                return f"API error {e.response.status_code}: {e.response.text}"
        except Exception as e:
            return f"Error: {e}"

    def _format_features(self, profile: dict[str, Any]) -> str:
        labels = [
            ("logins today", "logon_count"),
            ("USB insertions", "usb_insertions"),
            ("USB insertions after hours", "usb_after_hours"),
            ("file accesses", "file_access_count"),
            ("sensitive files accessed", "sensitive_file_count"),
            ("file accesses after hours", "after_hours_file_count"),
            ("emails sent", "emails_sent"),
            ("emails to external domains", "external_email_count"),
            ("suspicious keywords in email", "suspicious_keyword_count"),
            ("job-search site visits", "job_search_visits"),
            ("cloud-storage site visits", "cloud_storage_visits"),
            ("suspicious site visits", "suspicious_site_visits"),
            ("late-night login flag", "has_late_night_login"),
            ("weekend login flag", "has_weekend_login"),
        ]
        lines: list[str] = []
        for label, key in labels:
            if key not in profile:
                continue
            val = profile[key]
            if isinstance(val, bool):
                val = "Yes" if val else "No"
            elif isinstance(val, float):
                val = f"{val:.1f}"
            lines.append(f"  - {label}: {val}")
        return "\n".join(lines) if lines else "  - (no features available)"


# ---------- heuristic fallback (used by /api/user/<id>/explanation) ------- #

def explain_user_heuristic(
    results_df, profiles_df, user_id: str, top_n_days: int = 5
) -> dict[str, Any]:
    """Offline, rule-based explainer kept as a safety net."""
    user_results = results_df[results_df["user"] == user_id]
    if user_results.empty:
        raise ValueError(f"user {user_id} not in results")

    summary = {
        "days": int(len(user_results)),
        "avg_risk": round(float(user_results["risk_score"].mean()), 1),
        "max_risk": round(float(user_results["risk_score"].max()), 1),
        "critical_days": int((user_results["threat_level"] == "Critical").sum()),
        "high_days": int((user_results["threat_level"] == "High").sum()),
    }

    feat_cols = [
        "logon_count", "usb_insertions", "usb_after_hours",
        "file_access_count", "sensitive_file_count", "after_hours_file_count",
        "emails_sent", "external_email_count", "suspicious_keyword_count",
        "job_search_visits", "cloud_storage_visits", "suspicious_site_visits",
    ]
    user_profiles = profiles_df[profiles_df["user"] == user_id]
    merged = user_results.merge(user_profiles, on=["user", "day"], how="left")
    merged = merged.sort_values("risk_score", ascending=False).head(top_n_days)
    feat_cols = [c for c in feat_cols if c in merged.columns]
    totals = {c: float(merged[c].sum() or 0) for c in feat_cols}

    reasons: list[str] = []
    if summary["critical_days"] > 0:
        reasons.append(
            f"Hit Critical threat level on {summary['critical_days']} day(s) "
            f"(avg risk {summary['avg_risk']}, max {summary['max_risk']})."
        )
    if totals.get("usb_insertions", 0) > 0:
        ah = totals.get("usb_after_hours", 0)
        reasons.append(
            f"USB activity across worst {top_n_days} day(s): "
            f"{int(totals['usb_insertions'])} insertions"
            + (f", {int(ah)} after office hours." if ah > 0 else ".")
        )
    if totals.get("after_hours_file_count", 0) > 0:
        reasons.append(
            f"{int(totals['after_hours_file_count'])} file access(es) outside "
            "office hours on worst days."
        )
    if totals.get("sensitive_file_count", 0) > 0:
        reasons.append(
            f"Touched files matching sensitive keywords "
            f"{int(totals['sensitive_file_count'])} time(s)."
        )
    if totals.get("external_email_count", 0) > 0:
        reasons.append(
            f"Sent {int(totals['external_email_count'])} email(s) to external "
            "recipients on worst days."
        )
    if not reasons:
        reasons.append(
            "Behaviour deviates from this user's 30-day baseline; no single "
            "raw signal stands out, but the combined pattern is unusual."
        )

    if summary["max_risk"] >= 80:
        rec = (
            "Open an incident: pull DLP logs for the flagged days, freeze USB "
            "writes, and interview the user's manager before close of business."
        )
    elif summary["max_risk"] >= 60:
        rec = "Escalate to Tier-2 review and add to watchlist for 14 days."
    else:
        rec = "Monitor for 7 days; re-evaluate if pattern persists."

    return {
        "summary": (
            f"User {user_id}: {summary['critical_days']} Critical + "
            f"{summary['high_days']} High day(s) over {summary['days']} active day(s); "
            f"average risk {summary['avg_risk']} / 100."
        ),
        "reasons": reasons[:5],
        "recommendation": rec,
    }
