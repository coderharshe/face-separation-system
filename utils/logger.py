"""
utils/logger.py — Structured, colourful logging with loguru.

One call to `setup_logger()` configures the global logger for the entire app.
"""
import sys
from pathlib import Path
from loguru import logger


def setup_logger(log_level: str = "INFO", log_file: Path | None = None) -> None:
    """
    Configure the loguru global logger.

    Args:
        log_level: Console log level ("DEBUG", "INFO", "WARNING", "ERROR").
        log_file:  Optional path for a rotating file log (always at DEBUG level).
    """
    logger.remove()  # Remove the default stderr handler

    # ── Console handler ───────────────────────────────────────────────────────
    logger.add(
        sys.stdout,
        level=log_level,
        colorize=True,
        format=(
            "<green>{time:HH:mm:ss}</green> "
            "| <level>{level: <8}</level> "
            "| <cyan>{message}</cyan>"
        ),
    )

    # ── File handler (optional) ───────────────────────────────────────────────
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_file),
            level="DEBUG",
            rotation="20 MB",
            retention="7 days",
            encoding="utf-8",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        )
