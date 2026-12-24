#!/usr/bin/env python3
"""Deterministic character n-gram hashing and filename normalization."""

from __future__ import annotations

import re
import zlib

import numpy as np

_CAMEL_LOWER_UPPER = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SEPARATORS = re.compile(r"[-_.]+")
_WHITESPACE = re.compile(r"\s+")

DEFAULT_DIM = 512


def normalize_text(text: str) -> str:
    """Normalize a filename or query string for fuzzy n-gram matching.

    Splits CamelCase boundaries, replaces hyphens, underscores, and dots with
    spaces, lowercases everything, and collapses repeated whitespace.
    """
    s = _CAMEL_ACRONYM.sub(r"\1 \2", text)
    s = _CAMEL_LOWER_UPPER.sub(r"\1 \2", s)
    s = _SEPARATORS.sub(" ", s)
    s = _WHITESPACE.sub(" ", s).strip().lower()
    return s


def char_ngram_vector(text: str, dim: int = DEFAULT_DIM) -> np.ndarray:
    """Compute an L2-normalized character 3-gram and 4-gram hashed vector.

    Uses ``zlib.crc32`` so hash indices are deterministic across Python
    processes regardless of ``PYTHONHASHSEED``.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")

    vec = np.zeros(dim, dtype=np.float32)
    normalized = normalize_text(text)
    if not normalized:
        return vec

    for word in normalized.split(" "):
        padded = f"<{word}>"
        length = len(padded)
        for n in (3, 4):
            if length < n:
                continue
            for i in range(length - n + 1):
                chunk = padded[i : i + n].encode("utf-8")
                idx = (zlib.crc32(chunk) & 0xFFFFFFFF) % dim
                vec[idx] += 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm

    return vec
