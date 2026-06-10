"""Pluggable delivery channels for insider-threat alerts.

Each channel implements:
    - `available` property: True iff its config is present in the env / OS
    - `name` class attribute
    - `send(alert) -> bool`: returns True on success, False on failure

Channels are best-effort: a single failure does not break the dispatcher.
Add a new channel by subclassing `Channel` and registering it in `CHANNELS`.
"""
from __future__ import annotations

import json
import os
import smtplib
import subprocess
import sys
from email.message import EmailMessage

import requests

from src.alerting.log import Alert
from src.utils.env import load_dotenv

load_dotenv()


class Channel:
    name: str = "base"

    @property
    def available(self) -> bool:
        return False

    def send(self, alert: Alert) -> bool:
        raise NotImplementedError

    @staticmethod
    def _format(alert: Alert) -> tuple[str, str]:
        """Return (subject, body) suitable for email / telegram / console."""
        subject = f"[INSIDER THREAT] {alert.threat_level} — {alert.user} ({alert.risk_score:.0f}/100)"
        body = (
            f"User:         {alert.user}\n"
            f"Day:          {alert.day.isoformat()}\n"
            f"Risk score:   {alert.risk_score:.1f}/100\n"
            f"Threat level: {alert.threat_level}\n"
        )
        if alert.reason:
            body += f"\nReason:\n{alert.reason}\n"
        return subject, body


# ---------- console (always on) ------------------------------------------ #

class ConsoleChannel(Channel):
    name = "console"

    @property
    def available(self) -> bool:
        return True

    def send(self, alert: Alert) -> bool:
        subject, body = self._format(alert)
        print(f"\n>>> {subject}\n{body}", file=sys.stderr)
        return True


# ---------- email (SMTP) ------------------------------------------------- #

class EmailChannel(Channel):
    name = "email"

    def __init__(self) -> None:
        self.host = os.getenv("SMTP_HOST")
        self.port = int(os.getenv("SMTP_PORT", "587"))
        self.user = os.getenv("SMTP_USER")
        self.password = os.getenv("SMTP_PASSWORD")
        self.sender = os.getenv("ALERT_EMAIL_FROM", self.user or "")
        self.recipient = os.getenv("ALERT_EMAIL_TO")
        self.use_tls = os.getenv("SMTP_USE_TLS", "1") == "1"

    @property
    def available(self) -> bool:
        return all([self.host, self.user, self.password, self.recipient])

    def send(self, alert: Alert) -> bool:
        if not self.available:
            return False
        subject, body = self._format(alert)
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender
        msg["To"] = self.recipient
        msg.set_content(body)
        try:
            with smtplib.SMTP(self.host, self.port, timeout=15) as s:
                if self.use_tls:
                    s.starttls()
                s.login(self.user, self.password)
                s.send_message(msg)
            return True
        except Exception as e:
            print(f"  [email] send failed: {e}", file=sys.stderr)
            return False


# ---------- telegram (Bot API) ------------------------------------------- #

class TelegramChannel(Channel):
    name = "telegram"

    def __init__(self) -> None:
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")

    @property
    def available(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, alert: Alert) -> bool:
        if not self.available:
            return False
        subject, body = self._format(alert)
        text = f"*{subject}*\n```\n{body}```"
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
            r.raise_for_status()
            return True
        except Exception as e:
            print(f"  [telegram] send failed: {e}", file=sys.stderr)
            return False


# ---------- desktop (Windows toast via PowerShell) ----------------------- #

class DesktopChannel(Channel):
    name = "desktop"

    @property
    def available(self) -> bool:
        return sys.platform == "win32"

    def send(self, alert: Alert) -> bool:
        if not self.available:
            return False
        subject, _ = self._format(alert)
        body = f"User {alert.user} – risk {alert.risk_score:.0f}/100 on {alert.day.isoformat()}"
        ps_script = (
            "[Windows.UI.Notifications.ToastNotificationManager,"
            "Windows.UI.Notifications,ContentType=WindowsRuntime] | Out-Null;"
            "[Windows.Data.Xml.Dom.XmlDocument,"
            "Windows.Data.Xml.Dom.XmlDocument,ContentType=WindowsRuntime] | Out-Null;"
            f"$title = {json.dumps(subject)};"
            f"$msg = {json.dumps(body)};"
            "$template = @\"\n"
            "<toast><visual><binding template='ToastGeneric'>"
            "<text>$title</text><text>$msg</text>"
            "</binding></visual></toast>\n\"@;"
            "$xml = New-Object Windows.Data.Xml.Dom.XmlDocument;"
            "$xml.LoadXml($template);"
            "$toast = New-Object Windows.UI.Notifications.ToastNotification $xml;"
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
            "'InsiderThreatDetection').Show($toast);"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                check=True, capture_output=True, timeout=10,
            )
            return True
        except Exception as e:
            print(f"  [desktop] toast failed: {e}", file=sys.stderr)
            return False


# ---------- registry ---------------------------------------------------- #

CHANNELS: dict[str, type[Channel]] = {
    "console": ConsoleChannel,
    "email": EmailChannel,
    "telegram": TelegramChannel,
    "desktop": DesktopChannel,
}


def build_channels(names: list[str]) -> list[Channel]:
    """Instantiate the named channels; silently skip unknown names."""
    out: list[Channel] = []
    for n in names:
        cls = CHANNELS.get(n)
        if cls is None:
            print(f"  [WARN] unknown channel: {n}", file=sys.stderr)
            continue
        out.append(cls())
    return out
