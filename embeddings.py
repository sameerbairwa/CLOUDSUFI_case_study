"""
Pluggable embeddings layer.

Providers
---------
* **local** (default) — fastembed `BAAI/bge-small-en-v1.5` (ONNX, ultra-fast)

Selection via env var ``EMBED_PROVIDER=local``.
"""

from __future__ import annotations

import os
from typing import List

import numpy as np

from utils import env, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Provider: local  (fastembed — ONNX, ~1s cold start)
# ---------------------------------------------------------------------------

_LOCAL_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_local_model = None  # lazy singleton


def _load_local_model():
    """Lazy-load fastembed model (cached across calls)."""
    global _local_model
    if _local_model is None:
        logger.info("Loading local embedding model: %s …", _LOCAL_MODEL_NAME)
        from fastembed import TextEmbedding
        _local_model = TextEmbedding(_LOCAL_MODEL_NAME)
        logger.info("Local embedding model loaded.")
    return _local_model


def warmup_local_model():
    """
    Pre-load the model. Call this from Streamlit with
    ``@st.cache_resource`` so it only runs once per server process.
    """
    return _load_local_model()


def _embed_local(texts: List[str]) -> np.ndarray:
    model = _load_local_model()
    embeddings = list(model.embed(texts))
    return np.asarray(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_embed_provider() -> str:
    """Return current provider string."""
    return env("EMBED_PROVIDER", "local").lower()


def get_embeddings(texts: List[str], provider: str | None = None) -> np.ndarray:
    """
    Embed a batch of texts.

    Parameters
    ----------
    texts : list[str]
        Texts to embed.
    provider : str, optional
        ``"local"`` currently.  Falls back to the ``EMBED_PROVIDER`` env var.

    Returns
    -------
    np.ndarray  — shape ``(len(texts), dim)``
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    prov = (provider or get_embed_provider()).lower()
    logger.info("Embedding %d text(s) with provider=%s", len(texts), prov)

    if prov == "local":
        return _embed_local(texts)
    else:
        raise ValueError(f"Unknown embed provider: {prov!r}. Use 'local'.")


def get_embedding_dimension(provider: str | None = None) -> int:
    """Return the embedding vector dimension for the active provider."""
    prov = (provider or get_embed_provider()).lower()
    if prov == "local":
        return 384   # BAAI/bge-small-en-v1.5
    else:
        raise ValueError(f"Unknown embed provider: {prov!r}")
