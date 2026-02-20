"""
Utility helpers: hashing, logging, shared constants.
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import List


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a consistently-configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# File hashing (for dedup)
# ---------------------------------------------------------------------------

def file_content_hash(data: bytes) -> str:
    """SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def env(key: str, default: str | None = None) -> str:
    """Read an env var or raise a clear error when required."""
    val = os.getenv(key, default)
    if val is None:
        raise EnvironmentError(
            f"Missing required environment variable: {key}. "
            f"Set it in .env or export it."
        )
    return val


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def truncate(text: str, max_chars: int = 40) -> str:
    """Return first *max_chars* characters followed by '…' if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"
