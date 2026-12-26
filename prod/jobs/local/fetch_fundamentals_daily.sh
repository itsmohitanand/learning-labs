#!/bin/bash
# Daily download of public power fundamentals into data/ (local research store; nothing here trades).
#   NPP generation mix + demand met, Grid-India weekly demand forecast + daily PSP, CEA outages, IEX DAM bid curves.
# Every step is re-runnable and skips what is already complete, so a missed day is caught up on the next run.
# Scheduled on the Mac by prod/deploy/local/com.learninglabs.fundamentals.plist (see prod/README.md).
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO" || exit 1
LOG_DIR="$REPO/data/logs"; mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/fundamentals_$(date +%Y%m%d).log"
LOCK="$REPO/data/.fundamentals.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +240 2>/dev/null)" ]; then rmdir "$LOCK"; mkdir "$LOCK"; else echo "$(date) already running" >>"$LOG"; exit 0; fi
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
PY="$REPO/.venv/bin/python"
export PYTHONPATH="$REPO"
run() { echo "=== $(date '+%F %T') $*" >>"$LOG"; "$@" >>"$LOG" 2>&1 || echo "!!! failed ($?): $*" >>"$LOG"; }
run "$PY" -m prod.tech.scrapers.fetch_power_fundamentals
run "$PY" -m prod.tech.scrapers.parse_grid_india_psp
run "$PY" -m prod.tech.outages
if pgrep -f "fetch_iex_curves" >/dev/null; then
  echo "=== $(date '+%F %T') skip IEX curves: another curve fetch is running" >>"$LOG"
else
  run "$PY" -m prod.tech.scrapers.fetch_iex_curves --days 3
fi
echo "=== $(date '+%F %T') done" >>"$LOG"
