"""Logging configuration with UTC rotating log files."""

import logging
from logging.handlers import RotatingFileHandler
import time

from btc_cli import config


def configure_logging() -> None:
    """Attach UTC rotating handlers for `logs/app.log` (INFO+) and `error.log` (ERROR+).

    Tests attach a NullHandler before importing `app.py`, preserving full isolation.
    """
    root = logging.getLogger()
    if root.handlers:
        return

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)sZ - %(levelname)s - %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime

    app_handler = RotatingFileHandler(
        config.LOGS_DIR / "app.log",
        maxBytes=5_000_000,
        backupCount=5,
        encoding="utf-8",
    )
    app_handler.setLevel(logging.INFO)
    app_handler.setFormatter(formatter)

    err_handler = RotatingFileHandler(
        config.ERROR_LOG,
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    err_handler.setLevel(logging.ERROR)
    err_handler.setFormatter(formatter)

    root.setLevel(logging.INFO)
    root.addHandler(app_handler)
    root.addHandler(err_handler)
