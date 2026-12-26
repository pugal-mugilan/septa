# config.py
"""
Central configuration for septa.

Reads secrets and service URLs from environment variables (loaded from .env
if present) and exposes them as module-level constants. Fails loudly at
import time if a required variable is missing.
"""

import os
from dotenv import load_dotenv


# Load variables from .env file into os.environ (silent if .env is absent)
load_dotenv()


def _require_env(name: str) -> str:
    """Return the environment variable, or raise a clear error if missing."""
    value = os.environ.get(name)
    if not value:
        raise ValueError(
            f"{name} is not set. "
            f"Copy .env.example to .env and fill in the value, "
            f"or export {name} in your shell before running."
        )
    return value


# --- Required from environment ---
ANTHROPIC_API_KEY: str = _require_env("ANTHROPIC_API_KEY")
CLASSIFIER_URL: str = _require_env("CLASSIFIER_URL")
RETRIEVER_URL: str = _require_env("RETRIEVER_URL")

# --- Hardcoded constants ---
MODEL: str = "claude-sonnet-4-6"
MAX_ITERATIONS: int = 10
MAX_TOKENS: int = 1024