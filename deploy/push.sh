#!/usr/bin/env bash
# Copy this project from your computer to the server. Run it on your computer.
#
#   deploy/push.sh root@SERVER_IP
#
# The web client is built here first, so the server does not need Node.
set -euo pipefail

HOST="${1:?usage: deploy/push.sh root@SERVER_IP}"
cd "$(dirname "$0")/.."

(cd web && npm install --no-audit --no-fund && npm run build)

rsync -az --delete \
  --exclude .venv --exclude node_modules --exclude .git \
  --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache \
  ./ "$HOST:/opt/companion/"

echo
echo "Copied. First time on this server, run:"
echo "  ssh $HOST bash /opt/companion/deploy/setup.sh"
echo "After a later change, restart the app instead:"
echo "  ssh $HOST 'chown -R companion: /opt/companion && systemctl restart companion'"
