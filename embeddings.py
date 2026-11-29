"""
Sentence embeddings: all-MiniLM-L6-v2, run through fastembed.

fastembed runs the model on ONNX Runtime, so there is no PyTorch to install.
The vectors match what sentence-transformers gives for this model (cosine
similarity 1.000000 on the same sentences), so switching did not change any
result in the README - the tests re-run those numbers to keep it that way.

fastembed stores downloaded models in the system temp folder by default, which
some systems clear on reboot. This keeps the model (about 90 MB, downloaded
once) in a per-user cache folder instead; set FASTEMBED_CACHE_PATH to choose
another place.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384


def cache_dir() -> str:
    if os.environ.get("FASTEMBED_CACHE_PATH"):
        return os.environ["FASTEMBED_CACHE_PATH"]
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return str(base / "fastembed")


@cache
def _model():
    from fastembed import TextEmbedding  # imported lazily: it loads ONNX Runtime

    return TextEmbedding(MODEL_NAME, cache_dir=cache_dir())


def embed(texts: Iterable[str]) -> np.ndarray:
    """One L2-normalised float32 row per text."""
    texts = list(texts)
    if not texts:
        return np.zeros((0, DIM), dtype=np.float32)
    vecs = np.asarray(list(_model().embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms
