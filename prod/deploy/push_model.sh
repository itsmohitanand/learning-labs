#!/usr/bin/env bash
# Copy the local models (gitignored) to Hetzner: MorningPulse (prod_models/latest.pkl) and the newest OvernightJump
# month model (prod_models/oj_monthly_<YYYY-MM>.pkl). Run after every retrain (`train_monthly_model`, `train_oj_monthly`).
set -euo pipefail

HOST="${HETZNER_HOST:-root@65.21.104.54}"
KEY="${HETZNER_KEY:-$HOME/.ssh/hetzner-prep}"
APP_DIR="/opt/mcx-trader"
cd "$(dirname "$0")/../.."

SRC="$(python3 -c 'import os,sys;print(os.path.realpath(sys.argv[1]))' prod_models/latest.pkl)"
NAME="$(basename "$SRC")"
ssh -i "$KEY" "$HOST" "mkdir -p $APP_DIR/prod_models"
scp -i "$KEY" "$SRC" "$HOST:$APP_DIR/prod_models/$NAME.tmp"
ssh -i "$KEY" "$HOST" "cd $APP_DIR/prod_models && mv $NAME.tmp $NAME && ln -sfn $NAME latest.pkl && ls -la latest.pkl $NAME"

OJ="$(ls prod_models/oj_monthly_*.pkl 2>/dev/null | sort | tail -1)"
if [ -n "$OJ" ]; then
  scp -i "$KEY" "$OJ" "$HOST:$APP_DIR/prod_models/$(basename "$OJ").tmp"
  ssh -i "$KEY" "$HOST" "cd $APP_DIR/prod_models && mv $(basename "$OJ").tmp $(basename "$OJ") && ls -la $(basename "$OJ")"
fi
