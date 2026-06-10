"""AI agent tests — heuristic offline + AlertExplainer with mocked API."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.ai_agent.explainer import AlertExplainer, explain_user_heuristic
from src.config import settings


@pytest.fixture(scope="module")
def datasets():
    results = pd.read_parquet(settings.PROCESSED_DIR / "results.parquet")
    profiles = pd.read_parquet(settings.PROCESSED_DIR / "daily_profiles.parquet")
    results["day"] = pd.to_datetime(results["day"])
    profiles["day"] = pd.to_datetime(profiles["day"])
    return results, profiles


def test_heuristic_known_user_shape(datasets):
    results, profiles = datasets
    user = results.sort_values("risk_score", ascending=False).iloc[0]["user"]
    out = explain_user_heuristic(results, profiles, user)
    assert isinstance(out["summary"], str) and out["summary"]
    assert 1 <= len(out["reasons"]) <= 5
    assert isinstance(out["recommendation"], str) and out["recommendation"]


def test_heuristic_unknown_user_raises(datasets):
    results, profiles = datasets
    with pytest.raises(ValueError):
        explain_user_heuristic(results, profiles, "NOT_A_USER_999")


def test_alert_explainer_requires_api_key(monkeypatch):
    """Missing key surfaces as a clear ValueError, not a cryptic crash."""
    monkeypatch.setattr("src.ai_agent.explainer.OPENROUTER_API_KEY", None)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        AlertExplainer()


def test_alert_explainer_calls_api_and_returns_content(monkeypatch):
    """End-to-end of AlertExplainer.explain() with the HTTP call mocked out."""
    monkeypatch.setattr("src.ai_agent.explainer.OPENROUTER_API_KEY", "test-key")

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "choices": [{"message": {"content": "  USB exfil signal dominates.  "}}]
    }
    fake_response.raise_for_status = MagicMock()

    with patch("src.ai_agent.explainer.requests.post", return_value=fake_response) as post:
        explainer = AlertExplainer(model="mistralai/mistral-7b-instruct:free")
        text = explainer.explain(
            user_id="MPM0220",
            daily_profile={
                "logon_count": 5, "usb_insertions": 12.0,
                "usb_after_hours": 3.0, "file_access_count": 26.0,
            },
            risk_score=99.1,
            threat_level="Critical",
        )

    assert text == "USB exfil signal dominates."
    post.assert_called_once()
    sent = post.call_args.kwargs["json"]
    assert sent["model"] == "mistralai/mistral-7b-instruct:free"
    assert "MPM0220" in sent["messages"][0]["content"]
    assert "99.1" in sent["messages"][0]["content"]
