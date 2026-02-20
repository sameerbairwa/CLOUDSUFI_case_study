"""
Groq LLM client.

Uses the Groq Python SDK to call the **gpt-oss-120b** model via the
chat completions API.  Handles missing API keys and retries once on failure.
"""

from __future__ import annotations

import time
from typing import Optional

from utils import env, get_logger

logger = get_logger(__name__)

_MODEL = "openai/gpt-oss-120b"
_MAX_RETRIES = 1


def _get_client():
    """Build a Groq client (reads key from env)."""
    api_key = env("GROQ_API_KEY")
    from groq import Groq
    return Groq(api_key=api_key)


def generate_answer(
    prompt: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
    model: str = _MODEL,
) -> str:
    """
    Send *prompt* to Groq and return the assistant's text.

    Parameters
    ----------
    prompt : str
        The full system+user prompt (we send as a single user message).
    temperature : float
        Sampling temperature (default 0 for deterministic output).
    max_tokens : int
        Maximum output tokens.
    model : str
        Model identifier on Groq.

    Returns
    -------
    str — the model's reply text.

    Raises
    ------
    EnvironmentError
        If ``GROQ_API_KEY`` is not set.
    RuntimeError
        If the API call fails after retries.
    """
    client = _get_client()

    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            logger.info(
                "Groq API call (model=%s, attempt=%d/%d)",
                model, attempt + 1, _MAX_RETRIES + 1,
            )
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = response.choices[0].message.content
            logger.info("Groq response received (%d chars).", len(text))
            return text.strip()
        except Exception as exc:
            last_exc = exc
            logger.warning("Groq API error (attempt %d): %s", attempt + 1, exc)
            if attempt < _MAX_RETRIES:
                time.sleep(1)

    raise RuntimeError(
        f"Groq API call failed after {_MAX_RETRIES + 1} attempts: {last_exc}"
    ) from last_exc
