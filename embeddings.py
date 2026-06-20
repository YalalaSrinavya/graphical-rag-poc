"""
Local embedding helper backed by Ollama.

Generates real semantic embeddings via Ollama's ``/api/embeddings`` endpoint
using ``EMBED_MODEL`` (default: ``nomic-embed-text``). If Ollama is not
reachable, it falls back to a deterministic hash-based pseudo-embedding so the
system still runs offline (retrieval quality will be degraded in that mode).
"""
import hashlib
from typing import List

import requests

from config import EMBED_MODEL, EMBEDDING_DIMENSION, OLLAMA_BASE_URL

_warned_fallback = False


def _hash_embedding(text: str, dim: int = EMBEDDING_DIMENSION) -> List[float]:
    """Deterministic fallback embedding (NOT semantic)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values: List[float] = []
    # Expand the 32-byte digest into `dim` pseudo-random floats in [-0.5, 0.5].
    counter = 0
    while len(values) < dim:
        block = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
        for byte in block:
            values.append(byte / 255.0 - 0.5)
            if len(values) >= dim:
                break
        counter += 1
    return values


def embed_text(text: str) -> List[float]:
    """
    Embed text using the local Ollama embedding model.

    Falls back to a deterministic hash embedding if Ollama is unavailable.
    """
    global _warned_fallback
    text = text or ""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=60,
        )
        response.raise_for_status()
        embedding = response.json().get("embedding")
        if embedding:
            return [float(x) for x in embedding]
        raise ValueError("Empty embedding returned by Ollama")
    except Exception as e:
        if not _warned_fallback:
            print(
                f"[embeddings] WARNING: Ollama embedding unavailable ({e}). "
                f"Falling back to non-semantic hash embeddings. "
                f"Start Ollama and run `ollama pull {EMBED_MODEL}` for real retrieval."
            )
            _warned_fallback = True
        return _hash_embedding(text)
