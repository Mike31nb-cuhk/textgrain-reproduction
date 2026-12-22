"""Appendix B: shared-key speculative sampling with JOINT block verification.

The callbacks must return the actual, corrected watermarked distributions, with
compatible token IDs. This model-independent implementation verifies the sampling
law; it does not claim a speedup or implement Transformers cache rollback.
"""

import numpy as np

from .core import probability_vector


def verification_probabilities(proposals, draft, target):
    """Equations (B.1)--(B.2). target contains K+1 conditional distributions."""
    k = len(proposals)
    if k < 1 or len(draft) != k or len(target) != k + 1:
        raise ValueError("Expected K proposals/draft laws and K+1 target laws")
    draft = [probability_vector(p) for p in draft]
    target = [probability_vector(p) for p in target]
    if any(len(p) != len(target[0]) for p in draft + target):
        raise ValueError("Draft and target must use the same vocabulary")
    r = np.ones(k + 1)
    for i, token in enumerate(proposals):
        if not 0 <= token < len(draft[i]) or draft[i][token] <= 0:
            raise ValueError("A proposal must have positive draft probability")
        r[i + 1] = min(r[i] * target[i][token] / draft[i][token], 1.0)
    h = np.empty(k)
    for i in range(1, k):
        z = np.maximum(r[i] * target[i] - draft[i], 0).sum()
        denominator = z + 1 - r[i]
        h[i - 1] = z / denominator if denominator > 0 else 1.0
    h[-1] = r[-1]
    return r, h


def residual_distribution(kept, r, draft, target):
    """Equation (B.3); never apply the watermark a second time to the residual."""
    mass = np.maximum(r[kept] * target[kept] - draft[kept], 0)
    if mass.sum() <= 0:
        raise ArithmeticError("An impossible correction branch was selected")
    return mass / mass.sum()


def speculative_step(prefix, draft_fn, target_fn, rng, *, draft_length=3, target_batch_fn=None):
    if draft_length < 1:
        raise ValueError("draft_length must be positive")
    prefix = tuple(prefix)
    proposals, draft = [], []
    for _ in range(draft_length):
        p = probability_vector(draft_fn(prefix + tuple(proposals)))
        token = int(rng.choice(len(p), p=p))
        draft.append(p)
        proposals.append(token)
    contexts = [prefix + tuple(proposals[:i]) for i in range(draft_length + 1)]
    # A caller with a compatible backend can evaluate these in one target pass.
    target = (target_batch_fn(contexts) if target_batch_fn is not None
              else [target_fn(ctx) for ctx in contexts])
    target = [probability_vector(p) for p in target]
    r, h = verification_probabilities(proposals, draft, target)
    passed = np.flatnonzero(rng.random(draft_length) <= h)
    kept = int(passed[-1] + 1) if len(passed) else 0
    p = target[-1] if kept == draft_length else residual_distribution(kept, r, draft, target)
    extra = int(rng.choice(len(p), p=p))
    return proposals[:kept] + [extra], {"proposed": draft_length, "retained": kept}


def speculative_generate(prefix, draft_fn, target_fn, rng, *, max_new_tokens, draft_length=3,
                         eos_token_id=None, target_batch_fn=None):
    tokens, stats = [], {"steps": 0, "proposed": 0, "retained": 0}
    while len(tokens) < max_new_tokens:
        block, info = speculative_step(tuple(prefix) + tuple(tokens), draft_fn, target_fn,
                                      rng, draft_length=draft_length, target_batch_fn=target_batch_fn)
        stats["steps"] += 1
        stats["proposed"] += info["proposed"]
        stats["retained"] += info["retained"]
        for token in block:
            tokens.append(token)
            if len(tokens) == max_new_tokens or token == eos_token_id:
                return tokens, stats
    return tokens, stats
