# Oracle Cloud Linux Deployment (`eu-madrid-1`, Ubuntu 24.04)

One-command bootstrap for an Always Free OCI instance (`VM.Standard.A1.Flex` or `VM.Standard.E2.1.Micro`) running UTC `systemd` timers.

## Day-0 Steps Once `DariSant/oci-slot-watcher` Claims a VM

1. **Get the VM Public IPv4** from the GitHub Issue or OCI CLI:
   ```powershell
   oci compute instance list-vnics --instance-id <INSTANCE_OCID> --query "data[0].\"public-ip\"" --raw-output
   ```

2. **SSH into the VM** using your OCI key:
   ```powershell
   ssh -i C:\Users\dsant\.ssh\oracle_btc_cli ubuntu@<PUBLIC_IP>
   ```

3. **Run `setup.sh`** on the VM (sets UTC, adds 2G swap if < 2 GB RAM, installs `uv`, clones `test/oracle-paper-study`, runs `uv run pytest`, installs systemd timers & logrotate):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/DariSant/bitcoin-ai-cli/test/oracle-paper-study/deploy/linux/setup.sh -o setup.sh
   sudo bash setup.sh
   ```
   *(Or push your branch first / copy `setup.sh` if the branch isn't pushed to GitHub yet.)*

4. **Verify Binance Futures & Gemini API access** (must return HTTP `200`, not `451` geo-block):
   ```bash
   curl -s -o /dev/null -w "%{http_code}\n" https://fapi.binance.com/fapi/v1/ping
   curl -s -o /dev/null -w "%{http_code}\n" https://generativelanguage.googleapis.com/
   ```

5. **Populate `/etc/btc-cli/env`** (already `chmod 600`):
   ```bash
   sudo nano /etc/btc-cli/env
   ```
   Set `GEMINI_API_KEY` and `HEALTHCHECKS_PING_URL`. Optionally copy `quota-reader.json` to `/etc/btc-cli/quota-reader.json` (`chmod 600`) and set `GEMINI_QUOTA_KEY_FILE=/etc/btc-cli/quota-reader.json`.

6. **Enable the 4 UTC timers**:
   ```bash
   sudo systemctl enable --now btc-cli-run.timer btc-cli-resolve.timer btc-cli-check.timer btc-cli-backup.timer
   systemctl list-timers 'btc-cli-*'
   ```

7. **Disable the Windows Task Scheduler job** immediately so two machines never share one API key:
   ```powershell
   schtasks /change /tn "BTC_CLI\paper_run" /disable
   ```

## Generating & Copying Study Checkpoint Reports

On the VM:
```bash
sudo -u ubuntu bash -lc 'set -a && source /etc/btc-cli/env && set +a && cd /opt/btc-cli && ~/.local/bin/uv run app.py experiment report'
```

Copy to your Windows PC:
```powershell
scp -i C:\Users\dsant\.ssh\oracle_btc_cli ubuntu@<PUBLIC_IP>:/var/lib/btc-cli/output_alpha/experiment/oracle-2026-12/report.html .\report.html
```
