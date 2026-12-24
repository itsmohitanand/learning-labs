"""Position state file (data/prod_runs/autotrade_state.json) and event log (autotrade_log.jsonl)."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict

from prod.tech.autotrade.rules import Position
from prod.tech.config import PROD_REPORTS_DIR

STATE_PATH = PROD_REPORTS_DIR / "autotrade_state.json"
LOG_PATH = PROD_REPORTS_DIR / "autotrade_log.jsonl"


def load_position() -> Position | None:
    raw = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    return Position(**raw["position"]) if raw.get("position") else None


def save_position(pos: Position | None) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"position": asdict(pos) if pos else None,
                               "updated": dt.datetime.now().isoformat(timespec="seconds")}, indent=2))
    tmp.replace(STATE_PATH)


def log(event: str, **kw) -> None:
    rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "event": event, **kw}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps(rec, default=str), flush=True)
