"""Telegram alerts. Needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env; without them it only prints.

An alert must never break trading, so every failure here is swallowed and printed.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

from prod.tech.excom import _load_dotenv


def notify(text: str) -> bool:
    print(f"[notify] {text}", flush=True)
    _load_dotenv()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        return False
    try:
        data = urllib.parse.urlencode({"chat_id": chat, "text": f"[MCX] {text}"}).encode()
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=10) as r:
            return bool(json.loads(r.read()).get("ok"))
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] Telegram send failed: {exc}", flush=True)
        return False
