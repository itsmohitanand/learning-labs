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
"$UV_BIN" pip install --python .venv/bin/python polars obstore dhanhq

cp prod/deploy/mcx-token-refresh.service /etc/systemd/system/
cp prod/deploy/mcx-live-feed.service /etc/systemd/system/
cp prod/deploy/mcx-dashboard.service /etc/systemd/system/
cp prod/deploy/mcx-data-refresh.service /etc/systemd/system/
cp prod/deploy/mcx-data-refresh.timer /etc/systemd/system/
cp prod/deploy/Caddyfile /etc/caddy/Caddyfile

systemctl daemon-reload
systemctl enable mcx-token-refresh mcx-live-feed mcx-dashboard mcx-data-refresh.timer
systemctl restart mcx-token-refresh mcx-live-feed mcx-dashboard
systemctl start mcx-data-refresh.timer
systemctl reload caddy

systemctl status --no-pager mcx-token-refresh mcx-live-feed mcx-dashboard
