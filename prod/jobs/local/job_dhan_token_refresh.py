"""LOCAL JOB — Rolling 24h DhanHQ Access Token Renewal.

Refreshes `DHAN_ACCESS_TOKEN` in `.env` using `DhanLogin.renew_token` before
the 24-hour expiry (never logs the token value).

Usage:
  .venv/bin/python -m prod.jobs.local.job_dhan_token_refresh --dry-run
  .venv/bin/python -m prod.jobs.local.job_dhan_token_refresh
  .venv/bin/python -m prod.jobs.local.job_dhan_token_refresh --daemon --interval-hours 22
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import time
from pathlib import Path

from dhanhq import DhanLogin

from prod.tech.config import REPO_ROOT
from prod.tech.excom import _load_dotenv


def _update_dotenv_token(env_path: Path, new_token: str) -> None:
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    out: list[str] = []
    replaced = False
    for line in lines:
        if line.strip().startswith("DHAN_ACCESS_TOKEN="):
            out.append(f"DHAN_ACCESS_TOKEN={new_token}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"DHAN_ACCESS_TOKEN={new_token}")
    tmp = env_path.with_suffix(".env.tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    tmp.replace(env_path)


def _hours_until_expiry(token: str) -> float | None:
    try:
        payload_b64 = token.split(".")[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        exp = json.loads(base64.urlsafe_b64decode(payload_b64)).get("exp")
        if exp is None:
            return None
        return (float(exp) - time.time()) / 3600.0
    except Exception:
        return None


def renew_once(dry_run: bool = False, min_remaining_hours: float = 4.0) -> bool:
    env_path = REPO_ROOT / ".env"
    _load_dotenv(env_path)
    cid = os.environ.get("DHAN_CLIENT_ID", "").strip()
    tok = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
    if not cid or not tok:
        raise RuntimeError("Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN in .env")
    rem_h = _hours_until_expiry(tok)
    if rem_h is not None and rem_h > min_remaining_hours:
        print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Token still valid ({rem_h:.1f}h left > {min_remaining_hours:.1f}h); skipping renewal", flush=True)
        return False
    if dry_run:
        print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Dry-run OK (client_id={cid}, token_len={len(tok)}, rem_h={rem_h})", flush=True)
        return True

    resp = DhanLogin(cid).renew_token(tok)
    new_tok = None
    if isinstance(resp, dict):
        new_tok = resp.get("accessToken") or resp.get("token") or (resp.get("data") or {}).get("accessToken")
    elif isinstance(resp, str) and resp.count(".") == 2:
        new_tok = resp
    if not new_tok:
        raise RuntimeError(f"Unexpected renew_token response: {resp}")

    os.environ["DHAN_ACCESS_TOKEN"] = str(new_tok)
    _update_dotenv_token(env_path, str(new_tok))
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Renewed DHAN_ACCESS_TOKEN -> .env updated", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Rolling 24h DhanHQ token renewal")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--daemon", action="store_true", help="Keep running and renew every --interval-hours")
    ap.add_argument("--interval-hours", type=float, default=22.0)
    args = ap.parse_args()

    if not args.daemon:
        renew_once(dry_run=args.dry_run)
        return 0

    while True:
        try:
            renew_once(dry_run=args.dry_run)
        except Exception as exc:
            print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Renewal error: {exc}", flush=True)
        time.sleep(max(60.0, args.interval_hours * 3600.0))


if __name__ == "__main__":
    raise SystemExit(main())
