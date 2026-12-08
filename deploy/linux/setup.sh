#!/usr/bin/env bash
set -euo pipefail

# Bootstrap script for Bitcoin AI CLI on Oracle Cloud Ubuntu 24.04 (ARM64 or E2.1.Micro).
# Idempotent: safe to re-run to update systemd units or repo branch.

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo bash deploy/linux/setup.sh" >&2
  exit 1
fi

REPO_URL="${REPO_URL:-https://github.com/DariSant/bitcoin-ai-cli.git}"
BRANCH="${BRANCH:-test/oracle-paper-study}"
APP_DIR="${APP_DIR:-/opt/btc-cli}"
DATA_DIR="${DATA_DIR:-/var/lib/btc-cli}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/btc-cli}"
APP_USER="${APP_USER:-${SUDO_USER:-ubuntu}}"
APP_HOME="$(getent passwd "${APP_USER}" | cut -d: -f6)"
UV_BIN="${APP_HOME}/.local/bin/uv"

echo "[1/7] Setting system timezone to UTC..."
timedatectl set-timezone UTC

echo "[2/7] Checking RAM and swap (adds 2G swapfile if total RAM < 2048 MB)..."
TOTAL_MEM_MB="$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)"
if [[ "${TOTAL_MEM_MB}" -lt 2048 && ! -f /swapfile ]]; then
  if command -v fallocate >/dev/null 2>&1; then
    fallocate -l 2G /swapfile
  else
    dd if=/dev/zero of=/swapfile bs=1M count=2048 status=progress
  fi
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  if ! grep -q '^/swapfile ' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
  fi
  echo "Enabled 2G /swapfile (detected ${TOTAL_MEM_MB} MB RAM)."
fi

echo "[3/7] Installing OS prerequisites..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y git curl ca-certificates logrotate

if [[ ! -x "${UV_BIN}" ]]; then
  echo "Installing uv for ${APP_USER}..."
  su - "${APP_USER}" -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
fi

echo "[4/7] Deploying repository (${BRANCH}) to ${APP_DIR}..."
mkdir -p "${APP_DIR}" "${DATA_DIR}" "${BACKUP_DIR}" /etc/btc-cli
chown -R "${APP_USER}:${APP_USER}" "${APP_DIR}" "${DATA_DIR}" "${BACKUP_DIR}"
chown "${APP_USER}:${APP_USER}" /etc/btc-cli
chmod 700 /etc/btc-cli

if [[ -d "${APP_DIR}/.git" ]]; then
  su - "${APP_USER}" -c "cd '${APP_DIR}' && git fetch origin && git checkout '${BRANCH}' && git pull --ff-only origin '${BRANCH}'"
else
  su - "${APP_USER}" -c "git clone --branch '${BRANCH}' '${REPO_URL}' '${APP_DIR}'"
fi

echo "[5/7] Syncing locked Python dependencies and running offline tests..."
su - "${APP_USER}" -c "cd '${APP_DIR}' && '${UV_BIN}' sync --locked && '${UV_BIN}' run pytest"

echo "[6/7] Writing /etc/btc-cli/env template (mode 600)..."
ENV_FILE="/etc/btc-cli/env"
if [[ ! -f "${ENV_FILE}" ]]; then
  cat > "${ENV_FILE}" <<EOF
BTC_CLI_DATA_DIR=${DATA_DIR}
GEMINI_API_KEY=REPLACE_ME
HEALTHCHECKS_PING_URL=REPLACE_ME
EOF
  chown "${APP_USER}:${APP_USER}" "${ENV_FILE}"
  chmod 600 "${ENV_FILE}"
fi

if [[ -f /etc/btc-cli/quota-reader.json ]] && ! grep -q '^GEMINI_QUOTA_KEY_FILE=' "${ENV_FILE}"; then
  echo "GEMINI_QUOTA_KEY_FILE=/etc/btc-cli/quota-reader.json" >> "${ENV_FILE}"
fi

echo "[7/7] Installing systemd units and logrotate config..."
for unit in "${APP_DIR}/deploy/linux/systemd/"*.service "${APP_DIR}/deploy/linux/systemd/"*.timer; do
  name="$(basename "${unit}")"
  sed \
    -e "s|^User=.*|User=${APP_USER}|" \
    -e "s|^Group=.*|Group=${APP_USER}|" \
    -e "s|/opt/btc-cli|${APP_DIR}|g" \
    -e "s|/var/lib/btc-cli|${DATA_DIR}|g" \
    -e "s|/var/backups/btc-cli|${BACKUP_DIR}|g" \
    -e "s|/home/ubuntu/.local/bin/uv|${UV_BIN}|g" \
    "${unit}" > "/etc/systemd/system/${name}"
done

install -m 644 -o root -g root "${APP_DIR}/deploy/linux/logrotate-btc-cli" /etc/logrotate.d/btc-cli
sed -i "s|/var/lib/btc-cli|${DATA_DIR}|g" /etc/logrotate.d/btc-cli

systemctl daemon-reload

cat <<EOF

Setup complete. Next steps on this VM:
  1. Verify Binance Futures & Gemini API reachability (must NOT return HTTP 451):
       curl -s -o /dev/null -w "%{http_code}\n" https://fapi.binance.com/fapi/v1/ping
       curl -s -o /dev/null -w "%{http_code}\n" https://generativelanguage.googleapis.com/

  2. Fill secrets in ${ENV_FILE} (already chmod 600):
       sudo nano ${ENV_FILE}

  3. Run pre-flight check as ${APP_USER}:
       sudo -u ${APP_USER} bash -lc 'set -a && source ${ENV_FILE} && set +a && cd ${APP_DIR} && ${UV_BIN} run app.py check-setup'

  4. Enable and start all 4 timers:
       sudo systemctl enable --now btc-cli-run.timer btc-cli-resolve.timer btc-cli-check.timer btc-cli-backup.timer
       systemctl list-timers 'btc-cli-*'

  5. IMPORTANT — On your Windows PC, disable the local task so only Oracle calls Gemini:
       schtasks /change /tn "BTC_CLI\\paper_run" /disable
EOF
