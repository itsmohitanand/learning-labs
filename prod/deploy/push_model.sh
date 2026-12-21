#!/usr/bin/env bash
# Copy the local MorningPulse model (prod_models/latest.pkl, gitignored) to Hetzner.
# Run after every retrain (`train_model --save-model`): the 10:00 IST dry-run signal timer needs it.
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
