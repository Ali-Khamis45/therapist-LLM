#!/usr/bin/env bash
# Set up the companion on a fresh GPU server. Run it on the server, as root, after
# deploy/push.sh has copied the project to /opt/companion.
#
#   bash /opt/companion/deploy/setup.sh
#
# Written for Ubuntu 24.04 with the NVIDIA driver already installed (the GPU images of
# most cloud providers have it). Safe to run again: each step checks before it acts.
#
# It downloads and runs two installers from their publishers: uv (astral.sh) and
# Ollama (ollama.com). Read them first if you want to: the URLs are below.
set -euo pipefail

MODEL="${COMPANION_LLM_MODEL:-gemma3:4b}"
PARALLEL="${OLLAMA_NUM_PARALLEL:-4}"
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"

say() { printf '\n== %s\n' "$*"; }
stop() { printf 'Stopped: %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || stop "run this as root"
command -v nvidia-smi >/dev/null || stop "nvidia-smi not found. Use a GPU image that includes the NVIDIA driver."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || stop "the NVIDIA driver is installed but cannot see a GPU"
[[ -f "$APP_DIR/web/dist/index.html" ]] || stop "web/dist is missing. Copy the project with deploy/push.sh, which builds it."

say "User that runs the app"
id companion &>/dev/null || useradd --system --create-home --shell /usr/sbin/nologin companion
chown -R companion: "$APP_DIR"

say "uv (Python and packages)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi
uv --version

say "Ollama (runs the language model)"
if ! command -v ollama >/dev/null; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
# Several requests at once: the safety check and the reply run side by side, and more
# than one person can talk. Keep the model loaded so nobody waits for it.
mkdir -p /etc/systemd/system/ollama.service.d
cat > /etc/systemd/system/ollama.service.d/companion.conf <<UNIT
[Service]
Environment="OLLAMA_NUM_PARALLEL=$PARALLEL"
Environment="OLLAMA_KEEP_ALIVE=24h"
UNIT
systemctl daemon-reload
systemctl enable ollama
systemctl restart ollama
for _ in $(seq 30); do
  curl -fsS http://localhost:11434/api/version >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS http://localhost:11434/api/version >/dev/null || stop "Ollama did not start. See: journalctl -u ollama"

say "Model: $MODEL"
ollama pull "$MODEL"

say "Python packages"
runuser -u companion -- env HOME=/home/companion bash -c "cd '$APP_DIR' && uv sync --frozen"

say "Settings"
if [[ ! -f /etc/companion.env ]]; then
  install -m 640 -o root -g companion "$APP_DIR/deploy/companion.env.example" /etc/companion.env
  sed -i "s|^COMPANION_LLM_MODEL=.*|COMPANION_LLM_MODEL=$MODEL|" /etc/companion.env
  echo "Created /etc/companion.env"
else
  echo "Kept the existing /etc/companion.env"
fi

say "Service"
sed "s|@APP_DIR@|$APP_DIR|g" "$APP_DIR/deploy/companion.service" > /etc/systemd/system/companion.service
systemctl daemon-reload
systemctl enable companion
systemctl restart companion

say "Waiting for the app (the first start downloads the speech models, about 800 MB)"
for _ in $(seq 120); do
  curl -fsS http://localhost:7860/api/health 2>/dev/null && break
  sleep 2
done
echo
curl -fsS http://localhost:7860/api/health >/dev/null || stop "the app did not start. See: journalctl -u companion -n 80"

cat <<DONE

Ready. The app listens on this server's localhost only, so it is not public.
To use it from your computer, open a tunnel and leave it running:

  ssh -L 7860:localhost:7860 root@<this server's IP>

then open http://localhost:7860 in your browser.

Logs:      journalctl -u companion -f
Settings:  /etc/companion.env   (then: systemctl restart companion)
DONE
