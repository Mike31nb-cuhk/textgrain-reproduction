"""Keyed, deterministic Gumbel-max token selection for a comparison baseline.

This module is separate from textGrain's entropy-budget sampler. For a fixed
key and context, it produces the same Gumbel vector and hence the same argmax.
The HMAC-seeded PCG64 construction is a documented educational PRF choice, not
a claim of production cryptographic security.
"""

import hashlib
import hmac
import math
import struct
from collections.abc import Sequence

import numpy as np
from scipy.stats import gamma as gamma_distribution


def keyed_gumbel_max(probabilities, context: Sequence[int], key: bytes) -> int:
    """Return argmax_w [log p(w) + G_w(key, context)] deterministically.

    Drawing a fresh independent key gives the usual Gumbel-max categorical law
    over keys. Reusing the same key and context reuses the same Gumbel vector.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("probabilities must be a finite, nonnegative vector")
    total = float(p.sum())
    if total <= 0 or not np.isclose(total, 1.0, rtol=0, atol=1e-10):
        raise ValueError("probabilities must sum to one")
    if not isinstance(key, bytes) or not key:
        raise ValueError("key must be nonempty bytes")
    ids = tuple(int(token) for token in context)
    if any(token < 0 or token >= 2**64 for token in ids):
        raise ValueError("context token IDs must fit uint64")

    u = keyed_uniforms(len(p), ids, key)
    gumbels = -np.log(-np.log(u))

    positive = p > 0
    scores = np.full(p.shape, -np.inf, dtype=np.float64)
    scores[positive] = np.log(p[positive]) + gumbels[positive]
    return int(np.argmax(scores))


def keyed_uniforms(vocab_size: int, context: Sequence[int], key: bytes) -> np.ndarray:
    """Reconstruct the keyed U(0,1) vector used by this implementation."""
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size must be positive")
    if not isinstance(key, bytes) or not key:
        raise ValueError("key must be nonempty bytes")
    ids = tuple(int(token) for token in context)
    if any(token < 0 or token >= 2**64 for token in ids):
        raise ValueError("context token IDs must fit uint64")
    payload = b"textgrain-gumbel-max-v1\0" + struct.pack("<Q", len(ids))
    if ids:
        payload += struct.pack(f"<{len(ids)}Q", *ids)
    seed = int.from_bytes(hmac.new(key, payload, hashlib.sha256).digest(), "little")
    rng = np.random.Generator(np.random.PCG64(seed))
    u = rng.random(vocab_size)
    return np.clip(u, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))


def detect_gumbel_max(tokens, *, vocab_size: int, key: bytes, context_width: int = 4,
                      prompt_tokens=None, alpha: float = 0.01):
    """Aaronson's Gumbel watermark detector with Gamma(n, 1) null calibration.

    For each distinct context, score the observed token's reconstructed U value
    by -log(1-U). Repeated contexts are skipped so the same keyed vector is not
    counted as independent evidence twice.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if context_width < 1:
        raise ValueError("context_width must be positive")
    tokens = [int(x) for x in tokens]
    history = [] if prompt_tokens is None else [int(x) for x in prompt_tokens]
    if any(x < 0 or x >= vocab_size for x in history + tokens):
        raise ValueError("Token ID outside the configured vocabulary")
    seen, scores, positions = set(), [], []
    repeated = skipped = 0
    for i, token in enumerate(tokens):
        context = tuple(history[-context_width:])
        eligible = prompt_tokens is not None or len(history) >= context_width
        if not eligible:
            skipped += 1
        elif context in seen:
            repeated += 1
        else:
            seen.add(context)
            u = keyed_uniforms(vocab_size, context, key)[token]
            scores.append(float(-np.log1p(-u)))
            positions.append(i)
        history.append(token)
    n = len(scores)
    statistic = float(math.fsum(scores))
    threshold = float(gamma_distribution.isf(alpha, a=n, scale=1.0)) if n else None
    p_value = float(gamma_distribution.sf(statistic, a=n, scale=1.0)) if n else 1.0
    return {
        "n_scored": n, "statistic": statistic, "p_value": p_value,
        "threshold": threshold, "alpha": alpha,
        "detected": bool(n and statistic > threshold),
        "repeated_contexts": repeated, "skipped_without_context": skipped,
        "positions": positions, "scores": scores,
    }
