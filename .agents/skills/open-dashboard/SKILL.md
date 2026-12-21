---
name: open-dashboard
description: >-
  Sync the latest Dhan token, live MCX feed ticks, IEX data, and GCS sync status
  from Hetzner to the local workspace, then start and open the local Vue.js
  MorningPulse dashboard at http://127.0.0.1:8765.
---

# Open Local MorningPulse Dashboard

Follow these steps whenever the user asks to open or launch the local dashboard.

## 1. Sync Fresh State & Data from Hetzner

Sync `.env` (to get the latest renewed `DHAN_ACCESS_TOKEN` without rotating it), today's live MCX feed, IEX Parquets, and GCS sync status from Hetzner (`65.21.104.54`) using `BypassSandbox: true`:

```bash
TODAY=$(date +%F)
mkdir -p "data/mcx/live_feed/${TODAY}" data/prod_runs data/iex
rsync -az -e "ssh -i ~/.ssh/hetzner-prep" root@65.21.104.54:/opt/mcx-trader/.env .env
rsync -az -e "ssh -i ~/.ssh/hetzner-prep" "root@65.21.104.54:/opt/mcx-trader/data/mcx/live_feed/${TODAY}/" "data/mcx/live_feed/${TODAY}/"
rsync -az -e "ssh -i ~/.ssh/hetzner-prep" root@65.21.104.54:/opt/mcx-trader/data/prod_runs/data_sync_status.json data/prod_runs/data_sync_status.json
rsync -az -e "ssh -i ~/.ssh/hetzner-prep" root@65.21.104.54:/opt/mcx-trader/data/iex/*.parquet data/iex/
```

## 2. Start the Local Dashboard Server

Check if port `8765` already has an old process; if so, stop it first, then launch `prod.dashboard.server` as a daemon (`IsDaemon: true`, `BypassSandbox: true`):

```bash
lsof -ti:8765 | xargs kill 2>/dev/null || true
.venv/bin/python -m prod.dashboard.server --port 8765
```

## 3. Verify & Open in Browser

Verify `/api/state` returns `dhan_ok: True` and open the URL in the browser:

```bash
set -a && source .env && set +a
curl -s -u "${DASHBOARD_USER}:${DASHBOARD_PASS}" http://127.0.0.1:8765/api/state | .venv/bin/python -c "import sys, json; d=json.load(sys.stdin); print('dhan_ok:', d['dhan_ok'], '| pos:', d['position']['side'], d['position']['lots'], 'net_rs:', d['position']['net_rs'], '| ticks:', d['series']['packet_count'])"
open http://127.0.0.1:8765
```

Report the local URL (`http://127.0.0.1:8765`), live status (`dhan_ok`, position, tick count), and remind the user of `DASHBOARD_USER` (`beta-tester`) if needed (without printing `DHAN_ACCESS_TOKEN`).
