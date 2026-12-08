"""Offline validation for deploy/linux/ Oracle Cloud bootstrap scripts and systemd units."""

import re

from btc_cli import config

LINUX_DIR = config.PROJECT_ROOT / "deploy" / "linux"
SYSTEMD_DIR = LINUX_DIR / "systemd"
TIMERS = ("btc-cli-run", "btc-cli-resolve", "btc-cli-check", "btc-cli-backup")


def test_deploy_linux_files_exist():
    assert (LINUX_DIR / "setup.sh").is_file()
    assert (LINUX_DIR / "logrotate-btc-cli").is_file()
    assert (LINUX_DIR / "README.md").is_file()
    for name in TIMERS:
        assert (SYSTEMD_DIR / f"{name}.service").is_file(), name
        assert (SYSTEMD_DIR / f"{name}.timer").is_file(), name


def test_deploy_linux_has_strict_lf_line_endings_and_no_secrets():
    secret_pattern = re.compile(r"AIza[0-9A-Za-z_-]{10,}|hc-ping\.com/[0-9a-f-]{8}|BEGIN .*PRIVATE KEY|ocid1\.")
    files = [p for p in LINUX_DIR.rglob("*") if p.is_file()]
    assert files
    for path in files:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {path.relative_to(config.PROJECT_ROOT)}"
        text = raw.decode("utf-8")
        assert not secret_pattern.search(text), f"Secret-like pattern in {path.relative_to(config.PROJECT_ROOT)}"


def test_systemd_units_match_plan_specs():
    run_timer = (SYSTEMD_DIR / "btc-cli-run.timer").read_text(encoding="utf-8")
    assert "OnCalendar=*:0/30:30" in run_timer
    assert "Persistent=false" in run_timer

    run_service = (SYSTEMD_DIR / "btc-cli-run.service").read_text(encoding="utf-8")
    assert "SuccessExitStatus=0 3" in run_service
    assert "EnvironmentFile=/etc/btc-cli/env" in run_service
    assert "app.py run" in run_service

    resolve_service = (SYSTEMD_DIR / "btc-cli-resolve.service").read_text(encoding="utf-8")
    assert "app.py experiment resolve" in resolve_service
    assert "SuccessExitStatus=0 3" in resolve_service

    backup_service = (SYSTEMD_DIR / "btc-cli-backup.service").read_text(encoding="utf-8")
    assert "-mtime +14 -delete" in backup_service

    setup_sh = (LINUX_DIR / "setup.sh").read_text(encoding="utf-8")
    assert "timedatectl set-timezone UTC" in setup_sh
    assert "/swapfile" in setup_sh
    assert "sync --locked" in setup_sh
    assert "run pytest" in setup_sh
    assert "GEMINI_QUOTA_KEY_FILE=/etc/btc-cli/quota-reader.json" in setup_sh
