#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/mcx-trader"
UV_BIN="${UV_BIN:-/home/retrain/.local/bin/uv}"
if ! command -v "$UV_BIN" >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
fi

cd "$APP_DIR"
[ -f .env ] && chmod 600 .env
[ -f .gcloud_adc.json ] && chmod 600 .gcloud_adc.json

"$UV_BIN" venv .venv --python python3 --allow-existing 2>/dev/null || [ -d .venv ] || "$UV_BIN" venv .venv --python python3
# Exact locked versions (jax/xgboost/scipy) so prod_models/latest.pkl unpickles identically to where it was trained.
"$UV_BIN" export --frozen --no-hashes --no-emit-project --no-dev -o /tmp/mcx-requirements.txt
"$UV_BIN" pip install --python .venv/bin/python -r /tmp/mcx-requirements.txt

cp prod/deploy/mcx-token-refresh.service /etc/systemd/system/
cp prod/deploy/mcx-live-feed.service /etc/systemd/system/
cp prod/deploy/mcx-dashboard.service /etc/systemd/system/
cp prod/deploy/mcx-data-refresh.service /etc/systemd/system/
cp prod/deploy/mcx-data-refresh.timer /etc/systemd/system/
cp prod/deploy/mcx-morning-signal.service /etc/systemd/system/
cp prod/deploy/mcx-morning-signal.timer /etc/systemd/system/
cp prod/deploy/mcx-weekgap-entry.service prod/deploy/mcx-weekgap-entry.timer /etc/systemd/system/
cp prod/deploy/mcx-weekgap-close.service prod/deploy/mcx-weekgap-close.timer /etc/systemd/system/
cp prod/deploy/mcx-pnl-log.service prod/deploy/mcx-pnl-log.timer /etc/systemd/system/
cp prod/deploy/mcx-live-feed-premarket.service prod/deploy/mcx-live-feed-premarket.timer /etc/systemd/system/
cp prod/deploy/mcx-autotrade-morning.service prod/deploy/mcx-autotrade-morning.timer /etc/systemd/system/
cp prod/deploy/mcx-autotrade-evening.service prod/deploy/mcx-autotrade-evening.timer /etc/systemd/system/
cp prod/deploy/mcx-autotrade-afternoon.service prod/deploy/mcx-autotrade-afternoon.timer /etc/systemd/system/
cp prod/deploy/mcx-oj-signal.service prod/deploy/mcx-oj-signal.timer /etc/systemd/system/
cp prod/deploy/Caddyfile /etc/caddy/Caddyfile

systemctl daemon-reload
systemctl enable mcx-token-refresh mcx-live-feed mcx-dashboard mcx-data-refresh.timer mcx-morning-signal.timer \
  mcx-weekgap-entry.timer mcx-weekgap-close.timer mcx-pnl-log.timer mcx-live-feed-premarket.timer \
  mcx-autotrade-morning.timer mcx-autotrade-afternoon.timer mcx-autotrade-evening.timer mcx-oj-signal.timer
systemctl restart mcx-token-refresh mcx-dashboard
# Never cut the live tick feed during market hours (Mon-Fri 09:00-23:55 IST, the US-DST close): the running process keeps the code it
# started with, and it restarts itself nightly at the day rollover, which is when new feed code goes live.
DOW=$(TZ=Asia/Kolkata date +%u); HM=$(TZ=Asia/Kolkata date +%H%M)
if systemctl is-active --quiet mcx-live-feed && [ "$DOW" -le 5 ] && [ "$HM" -ge 0900 ] && [ "$HM" -lt 2356 ]; then
  echo "Market open: mcx-live-feed left running; new feed code goes live at the nightly rollover."
else
  systemctl restart mcx-live-feed
fi
systemctl start mcx-data-refresh.timer mcx-morning-signal.timer mcx-weekgap-entry.timer mcx-weekgap-close.timer mcx-pnl-log.timer mcx-live-feed-premarket.timer \
  mcx-autotrade-morning.timer mcx-autotrade-afternoon.timer mcx-autotrade-evening.timer mcx-oj-signal.timer
[ -f prod_models/latest.pkl ] || echo "WARN: prod_models/latest.pkl missing — run prod/deploy/push_model.sh locally"
ls prod_models/oj_monthly_*.pkl >/dev/null 2>&1 || echo "WARN: no prod_models/oj_monthly_*.pkl — OJ signal blocked until push_model.sh copies one"
[ -f prod_models/week_pulse_latest.pkl ] || echo "WARN: prod_models/week_pulse_latest.pkl missing — WeekGap timers will skip until it is copied"
systemctl reload caddy

systemctl status --no-pager mcx-token-refresh mcx-live-feed mcx-dashboard
