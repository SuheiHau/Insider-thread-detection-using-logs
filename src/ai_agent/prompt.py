"""Prompt construction for the LLM alert explainer.

Keeps prompt assembly out of explainer.py so it stays testable on its own
(and easy to swap if we move to a structured-output / JSON-mode API later).
"""
from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "You are a senior SOC (Security Operations Center) analyst reviewing an "
    "insider-threat alert produced by an unsupervised anomaly detector. You "
    "respond ONLY in JSON, with this exact shape:\n"
    '{"summary": "<one sentence, <= 25 words>",'
    ' "reasons": ["<bullet>", "<bullet>", ...],'
    ' "recommendation": "<one short action>"}\n'
    "Reasons must be concrete, drawn from the supplied evidence (cite numbers "
    "where possible). Limit to 5 reasons. Do not invent activity that is not "
    "in the evidence."
)


def build_user_prompt(user_id: str, summary: dict, top_days: list[dict]) -> str:
    """Return a compact, evidence-first prompt body for one user.

    summary: aggregate stats {avg_risk, max_risk, critical_days, high_days, days}
    top_days: list of the highest-risk days, each {day, risk_score, threat_level,
              features: {logon_count, usb_insertions, ...}}
    """
    payload: dict[str, Any] = {
        "user_id": user_id,
        "aggregate": summary,
        "highest_risk_days": top_days,
    }
    return (
        f"Alert for user {user_id}. Evidence below in JSON. Produce your "
        f"JSON verdict.\n\nEVIDENCE:\n{json.dumps(payload, default=str, indent=2)}"
    )
