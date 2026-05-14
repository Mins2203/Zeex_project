#!/usr/bin/env bash
# One-shot EC2 setup for ZEEX CCTV. Tested on Ubuntu 22.04 / 24.04.
#
# Usage:
#   sudo bash deploy/setup.sh
#
# Python environment selection (in priority order):
#   1. $ZEEX_PYTHON  (explicit path to a python binary)
#        sudo ZEEX_PYTHON=/home/ubuntu/miniconda3/envs/zeex/bin/python bash deploy/setup.sh
#   2. Auto-detect a conda env named 'zeex' under the run user's
#      miniconda3 / anaconda3 / miniforge3.
#   3. Fall back to creating a fresh venv at backend/.venv.
#
# Auto-detects project root and the user to run services as ($SUDO_USER).

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "ERROR: must run with sudo. Try:  sudo bash deploy/setup.sh" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN_USER="${SUDO_USER:-$(logname 2>/dev/null || echo ubuntu)}"
RUN_HOME="$(eval echo "~$RUN_USER")"

if ! id -u "$RUN_USER" >/dev/null 2>&1; then
  echo "ERROR: user '$RUN_USER' does not exist. Re-run as: sudo -u <user> ... or set SUDO_USER." >&2
  exit 1
fi

echo "==> project root : $PROJECT_ROOT"
echo "==> run user     : $RUN_USER  (home: $RUN_HOME)"
echo "==> storage      : S3-only (no local data dir is created)"

# ---------- detect python environment ----------
PY_BIN=""
PY_SOURCE=""

if [[ -n "${ZEEX_PYTHON:-}" ]]; then
  PY_BIN="$ZEEX_PYTHON"
  PY_SOURCE="explicit (\$ZEEX_PYTHON)"
else
  for d in "$RUN_HOME/miniconda3" "$RUN_HOME/anaconda3" "$RUN_HOME/miniforge3" \
           "/opt/miniconda3" "/opt/anaconda3" "/opt/miniforge3"; do
    cand="$d/envs/zeex/bin/python"
    if [[ -x "$cand" ]]; then
      PY_BIN="$cand"
      PY_SOURCE="conda env 'zeex' under $d"
      break
    fi
  done
fi

if [[ -z "$PY_BIN" ]]; then
  PY_SOURCE="fresh venv at backend/.venv"
fi
echo "==> python env   : $PY_SOURCE"

# ---------- system packages ----------
echo "==> System packages"
apt-get update
apt-get install -y --no-install-recommends \
  python3 python3-venv python3-pip python3-dev \
  build-essential pkg-config \
  libgl1 libglib2.0-0 ffmpeg \
  nginx curl ca-certificates

echo "==> Node.js 20 (NodeSource)"
if ! command -v node >/dev/null 2>&1; then
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
  apt-get install -y nodejs
fi

# ---------- Python deps ----------
if [[ -n "$PY_BIN" ]]; then
  echo "==> Installing Python deps into $PY_BIN"
  PIP_BIN="$(dirname "$PY_BIN")/pip"
  if [[ ! -x "$PIP_BIN" ]]; then
    sudo -u "$RUN_USER" "$PY_BIN" -m ensurepip --upgrade || true
    PIP_BIN="$(dirname "$PY_BIN")/pip"
  fi
  sudo -u "$RUN_USER" "$PY_BIN" -m pip install --upgrade pip wheel setuptools
  sudo -u "$RUN_USER" "$PY_BIN" -m pip install -r "$PROJECT_ROOT/backend/requirements.txt"
  UVICORN_BIN="$(dirname "$PY_BIN")/uvicorn"
else
  echo "==> Creating venv at $PROJECT_ROOT/backend/.venv"
  cd "$PROJECT_ROOT/backend"
  if [[ ! -d .venv ]]; then
    sudo -u "$RUN_USER" python3 -m venv .venv
  fi
  sudo -u "$RUN_USER" ./.venv/bin/pip install --upgrade pip wheel setuptools
  sudo -u "$RUN_USER" ./.venv/bin/pip install -r requirements.txt
  UVICORN_BIN="$PROJECT_ROOT/backend/.venv/bin/uvicorn"
fi

if [[ ! -x "$UVICORN_BIN" ]]; then
  echo "ERROR: expected uvicorn at $UVICORN_BIN after install" >&2
  exit 1
fi
echo "==> uvicorn      : $UVICORN_BIN"

# ---------- Frontend ----------
echo "==> Frontend build"
cd "$PROJECT_ROOT/frontend"
sudo -u "$RUN_USER" npm install
sudo -u "$RUN_USER" npm run build
NPM_BIN="$(command -v npm)"

# ---------- Systemd units (templated) ----------
echo "==> Systemd units"
for unit in zeex-backend.service zeex-frontend.service; do
  sed \
    -e "s|__ZEEX_ROOT__|$PROJECT_ROOT|g" \
    -e "s|__ZEEX_USER__|$RUN_USER|g" \
    -e "s|__ZEEX_UVICORN__|$UVICORN_BIN|g" \
    -e "s|__ZEEX_NPM__|$NPM_BIN|g" \
    "$PROJECT_ROOT/deploy/$unit" > "/etc/systemd/system/$unit"
done

systemctl daemon-reload
systemctl enable --now zeex-backend.service
systemctl enable --now zeex-frontend.service

# ---------- nginx ----------
echo "==> nginx site"
install -m 644 "$PROJECT_ROOT/deploy/nginx.conf" /etc/nginx/sites-available/zeex
ln -sf /etc/nginx/sites-available/zeex /etc/nginx/sites-enabled/zeex
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

echo
echo "==> Done."
echo "    Edit /etc/nginx/sites-available/zeex 'server_name' to match your EC2 host,"
echo "    then:  sudo nginx -t && sudo systemctl reload nginx"
echo
echo "Tail logs:"
echo "  journalctl -u zeex-backend  -f"
echo "  journalctl -u zeex-frontend -f"
