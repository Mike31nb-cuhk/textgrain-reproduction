"""Sections 2--3 and Appendix A of the supplied textGrain report.

All information measures use natural logarithms (nats). The PRF and balanced
permutation are explicit reproduction choices, consistent with textgrain-methods.md.
Sampling randomness is always separate from the key-derived randomness.
"""

from dataclasses import asdict, dataclass
import hashlib
import hmac
import math
import struct
from typing import Sequence

import numpy as np
from scipy.special import logsumexp, xlogy
from scipy.stats import gamma

EULER_GAMMA = float(np.euler_gamma)
GUMBEL_SD = math.pi / math.sqrt(6)


def probability_vector(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("Expected a finite, nonnegative probability vector")
    if not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-10):
        raise ValueError("Probabilities must sum to one")
    return p / p.sum()


def entropy(p, axis=None):
    """Shannon entropy, with 0 log 0 = 0; accepts empirical frequencies too."""
    p = np.asarray(p, dtype=np.float64)
    if np.any(p < 0) or not np.all(np.isfinite(p)):
        raise ValueError("Entropy requires finite nonnegative probabilities")
    return -np.sum(xlogy(p, p), axis=axis)


def mutual_information(joint):
    """MI of a joint frequency/probability table, including empty categories."""
    joint = np.asarray(joint, dtype=np.float64)
    if joint.ndim != 2 or np.any(joint < 0) or not np.all(np.isfinite(joint)):
        raise ValueError("Expected a finite nonnegative joint table")
    if joint.sum() <= 0:
        raise ValueError("The joint table must contain observations")
    joint = joint / joint.sum()
    product = joint.sum(axis=1)[:, None] * joint.sum(axis=0)[None, :]
    positive = joint > 0
    value = np.sum(joint[positive] * np.log(joint[positive] / product[positive]))
    return float(max(0, value))


@dataclass(frozen=True)
class WatermarkConfig:
    blocks: int = 16
    columns: int = 16
    context_width: int = 4

    def __post_init__(self):
        for name in ("blocks", "columns", "context_width"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class KeyedTable:
    partition: np.ndarray
    gumbels: np.ndarray
    column: int

    @property
    def costs(self):
        return -(self.gumbels - EULER_GAMMA) / GUMBEL_SD


def _rng(key: bytes, context: Sequence[int], domain: bytes):
    if not isinstance(key, bytes) or not key:
        raise ValueError("Use a nonempty bytes key")
    ids = tuple(int(x) for x in context)
    if any(x < 0 or x >= 2**64 for x in ids):
        raise ValueError("Context token IDs must fit uint64")
    payload = b"textgrain-edu-v1\0" + domain + b"\0"
    payload += struct.pack("<Q", len(ids)) + struct.pack(f"<{len(ids)}Q", *ids)
    seed = int.from_bytes(hmac.new(key, payload, hashlib.sha256).digest(), "little")
    # PCG64 is explicitly selected for versionable reproducibility, not advertised
    # as a cryptographically secure random stream. This is a research prototype.
    return np.random.Generator(np.random.PCG64(seed))


def keyed_table(vocab_size, context, key, config):
    """Independent domains for permutation, Gumbel table and selected column."""
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size must be positive")
    context = tuple(context[-config.context_width :])
    permutation = _rng(key, context, b"partition").permutation(vocab_size)
    partition = np.empty(vocab_size, dtype=np.int64)
    partition[permutation] = np.arange(vocab_size) % config.blocks
    u = _rng(key, context, b"gumbels").random((config.blocks, config.columns))
    u = np.clip(u, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    z = -np.log(-np.log(u))
    j = int(_rng(key, context, b"column").integers(config.columns))
    return KeyedTable(partition, z, j)


def block_probabilities(p, partition, blocks):
    return np.bincount(partition, weights=p, minlength=blocks)


def correct_marginals(x, rows, cols):
    """Equation (A.2): trim excess mass, then add the rank-one deficit."""
    x = np.asarray(x, dtype=np.float64).copy()
    if x.shape != (len(rows), len(cols)) or np.any(x < 0) or not np.all(np.isfinite(x)):
        raise ValueError("Invalid transport matrix")
    row_sums = x.sum(axis=1)
    scale = np.minimum(np.divide(rows, row_sums, out=np.ones_like(rows), where=row_sums > 0), 1)
    x *= scale[:, None]
    col_sums = x.sum(axis=0)
    scale = np.minimum(np.divide(cols, col_sums, out=np.ones_like(cols), where=col_sums > 0), 1)
    x *= scale[None, :]
    deficit_r = np.maximum(rows - x.sum(axis=1), 0)
    deficit_c = np.maximum(cols - x.sum(axis=0), 0)
    delta = deficit_r.sum()
    # Deficit sums can differ by roundoff. The remaining marginal residuals are
    # explicitly reported, rather than silently claiming exact floating-point sums.
    if delta > 0 and deficit_c.sum() > 0:
        x += np.outer(deficit_r, deficit_c) / delta
    return x


def coupling_kl(pi, rows):
    base = rows[:, None] / pi.shape[1]
    positive = pi > 0
    ratios = np.divide(pi, base, out=np.ones_like(pi), where=base > 0)
    return float(max(0, np.sum(pi[positive] * np.log(ratios[positive]))))


@dataclass
class CouplingResult:
    coupling: np.ndarray
    requested_beta: float
    target_beta: float
    achieved_beta: float
    entropy_loss: float
    token_entropy: float
    block_entropy: float
    regularization: float | None
    iterations: int
    converged: bool
    status: str
    row_error: float
    column_error: float
    raw_marginal_error: float

    def diagnostics(self):
        return {k: v for k, v in asdict(self).items() if k != "coupling"}


def solve_coupling(rows, costs, token_entropy, beta, *, tolerance=1e-5, max_iterations=200):
    """Algorithm A.1 verbatim in log space, including its finite-iteration limits.

    `converged` means the achieved *budget* is within tolerance; this is not an
    optimality certificate. Marginal correction does not enforce a strict budget.
    """
    rows = probability_vector(rows)
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or costs.shape[0] != len(rows) or costs.shape[1] < 1 or not np.all(np.isfinite(costs)):
        raise ValueError("Expected a finite B by m cost matrix")
    if not np.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    if not np.isfinite(token_entropy) or token_entropy < 0:
        raise ValueError("token_entropy must be finite and nonnegative")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Positive tolerance and iteration limit required")
    h_block = float(entropy(rows))
    if h_block > token_entropy + 1e-10:
        raise ValueError("Block entropy cannot exceed token entropy")
    m = costs.shape[1]
    cols = np.full(m, 1 / m)
    active = rows > 0
    rho = rows[active]
    c = costs[active]
    target = 0.0 if token_entropy == 0 else min(beta, (1 - 1e-8) * h_block / token_entropy, math.log(m) / token_entropy)

    def result(pi_small, loss, lam, iterations, converged, status, raw_error):
        pi = np.zeros_like(costs)
        pi[active] = pi_small
        return CouplingResult(
            pi, float(beta), float(target), float(loss / token_entropy if token_entropy else 0),
            float(loss), float(token_entropy), h_block, lam, iterations, bool(converged), status,
            float(np.max(np.abs(pi.sum(axis=1) - rows))),
            float(np.max(np.abs(pi.sum(axis=0) - cols))), float(raw_error),
        )

    if target == 0 or h_block == 0:
        return result(rho[:, None] * cols, 0, None, 0, True, "independent coupling", 0)
    lam = 1.0
    log_v = np.log(cols)
    log_rho = np.log(rho)
    log_cols = np.log(cols)
    delta = 1e-12 * h_block / token_entropy
    for iteration in range(1, max_iterations + 1):
        log_k = -c / lam
        log_u = log_rho - logsumexp(log_k + log_v[None, :], axis=1)
        log_v = log_cols - logsumexp(log_k + log_u[:, None], axis=0)
        log_v -= log_v.mean()
        log_u = log_rho - logsumexp(log_k + log_v[None, :], axis=1)
        log_pi = log_k + log_u[:, None]
        log_pi += log_cols[None, :] - logsumexp(log_pi, axis=0)[None, :]
        pi = np.exp(log_pi)
        raw_error = max(np.max(np.abs(pi.sum(axis=1) - rho)), np.max(np.abs(pi.sum(axis=0) - cols)))
        pi = correct_marginals(pi, rho, cols)
        loss = coupling_kl(pi, rho)
        achieved = loss / token_entropy
        converged = abs(achieved - target) <= tolerance
        if converged or iteration == max_iterations:
            status = "budget tolerance reached" if converged else "iteration limit reached"
            return result(pi, loss, lam, iteration, converged, status, raw_error)
        new_lam = float(np.clip(lam * math.sqrt(max(achieved, delta) / target), 1e-2, 1e2))
        log_v *= lam / new_lam
        lam = new_lam
    raise AssertionError("Unreachable")


def solve_coupling_bisect(rows, costs, token_entropy, beta, *, tolerance=1e-5,
                          marginal_tolerance=1e-10, max_iterations=60,
                          sinkhorn_iterations=10000):
    """Robust reference solver: converged log-domain Sinkhorn plus log-lambda bisection.

    Kept separate from ``solve_coupling`` so the paper-style reproduction remains
    unchanged. The outer search assumes the achieved KL decreases with lambda;
    every evaluated coupling is checked for marginal convergence. If the requested
    budget is not bracketed within the numerical lambda range, the best endpoint
    is returned with ``converged=False`` and an explicit status.
    """
    rows = probability_vector(rows)
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or costs.shape[0] != len(rows) or costs.shape[1] < 1 or not np.all(np.isfinite(costs)):
        raise ValueError("Expected a finite B by m cost matrix")
    if not np.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    if tolerance <= 0 or marginal_tolerance <= 0 or max_iterations < 1 or sinkhorn_iterations < 1:
        raise ValueError("Tolerances and iteration limits must be positive")
    if not np.isfinite(token_entropy) or token_entropy < 0:
        raise ValueError("token_entropy must be finite and nonnegative")
    h_block = float(entropy(rows))
    if h_block > token_entropy + 1e-10:
        raise ValueError("Block entropy cannot exceed token entropy")
    m = costs.shape[1]
    cols = np.full(m, 1 / m)
    active = rows > 0
    rho = rows[active]
    c = costs[active]
    target = 0.0 if token_entropy == 0 else min(
        beta, (1 - 1e-8) * h_block / token_entropy, math.log(m) / token_entropy)

    def result(pi_small, loss, lam, outer_it, inner_it, raw_error, budget_ok, status):
        pi = np.zeros_like(costs)
        pi[active] = pi_small
        achieved = loss / token_entropy if token_entropy else 0.0
        if budget_ok and raw_error > marginal_tolerance:
            status = "budget reached; pre-correction Sinkhorn residual above tolerance"
        return CouplingResult(
            pi, float(beta), float(target), float(achieved), float(loss),
            float(token_entropy), h_block, float(lam), int(outer_it),
            bool(budget_ok), status,
            float(np.max(np.abs(pi.sum(axis=1) - rows))),
            float(np.max(np.abs(pi.sum(axis=0) - cols))), float(raw_error),
        ), inner_it

    if target == 0 or h_block == 0:
        pi = rho[:, None] * cols
        out, inner = result(pi, 0.0, 1.0, 0, 0, 0.0, True, "independent coupling")
        return out

    def at_log_lambda(log_lam):
        target_lam = math.exp(log_lam)
        log_v = np.zeros(m)
        previous_lam = max(1.0, target_lam)
        stage_lambdas = [previous_lam]
        while stage_lambdas[-1] * .5 > target_lam:
            stage_lambdas.append(stage_lambdas[-1] * .5)
        if stage_lambdas[-1] != target_lam:
            stage_lambdas.append(target_lam)
        pi = np.outer(rho, cols)
        sinkhorn_error = math.inf
        iteration = 0
        for lam in stage_lambdas:
            if lam != previous_lam:
                log_v *= previous_lam / lam
            log_k = -c / lam
            stage_error = math.inf
            for iteration in range(1, sinkhorn_iterations + 1):
                log_u = np.log(rho) - logsumexp(log_k + log_v[None, :], axis=1)
                log_v = np.log(cols) - logsumexp(log_k + log_u[:, None], axis=0)
                log_v -= log_v.mean()
                if iteration == 1 or iteration % 5 == 0:
                    log_u = np.log(rho) - logsumexp(log_k + log_v[None, :], axis=1)
                    pi = np.exp(log_k + log_u[:, None] + log_v[None, :])
                    stage_error = max(np.max(np.abs(pi.sum(axis=1) - rho)),
                                      np.max(np.abs(pi.sum(axis=0) - cols)))
                    if stage_error <= marginal_tolerance:
                        break
            sinkhorn_error = stage_error
            previous_lam = lam
        pi = correct_marginals(pi, rho, cols)
        loss = coupling_kl(pi, rho)
        return lam, pi, loss, iteration, float(sinkhorn_error)

    log_low, log_high = math.log(1e-6), math.log(1e3)
    low = at_log_lambda(log_low)
    high = at_log_lambda(log_high)
    low_beta = low[2] / token_entropy
    high_beta = high[2] / token_entropy
    if low_beta < target - tolerance:
        out, inner = result(low[1], low[2], low[0], 0, low[3], low[4], False,
                            "target not reached at lower lambda bound")
        return out
    while high_beta > target + tolerance and log_high < math.log(1e12):
        log_high += math.log(10)
        high = at_log_lambda(log_high)
        high_beta = high[2] / token_entropy
    if high_beta > target + tolerance:
        out, inner = result(high[1], high[2], high[0], 0, high[3], high[4], False,
                            "target not reached at upper lambda bound")
        return out

    best = low if abs(low_beta - target) <= abs(high_beta - target) else high
    for outer in range(1, max_iterations + 1):
        mid_log = (log_low + log_high) / 2
        mid = at_log_lambda(mid_log)
        mid_beta = mid[2] / token_entropy
        best = mid
        if abs(mid_beta - target) <= tolerance:
            out, inner = result(mid[1], mid[2], mid[0], outer, mid[3], mid[4], True,
                                "budget and Sinkhorn marginals converged by bisection")
            return out
        if mid_beta > target:
            log_low = mid_log
        else:
            log_high = mid_log
    achieved = best[2] / token_entropy
    budget_ok = abs(achieved - target) <= tolerance
    out, inner = result(best[1], best[2], best[0], max_iterations, best[3], best[4],
                        budget_ok,
                        "bisection iteration limit reached")
    return out


def fixed_lambda_coupling(rows, costs, regularization, *, tolerance=1e-11, max_iterations=10000):
    """A converged fixed-lambda reference for checking Proposition A.1."""
    rows = probability_vector(rows)
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be positive")
    active = rows > 0
    rho = rows[active]
    costs = np.asarray(costs, dtype=float)
    m = costs.shape[1]
    cols = np.full(m, 1 / m)
    log_k = -costs[active] / regularization
    log_v = np.zeros(m)
    for _ in range(max_iterations):
        log_u = np.log(rho) - logsumexp(log_k + log_v[None, :], axis=1)
        log_v = np.log(cols) - logsumexp(log_k + log_u[:, None], axis=0)
        pi = np.exp(log_k + log_u[:, None] + log_v[None, :])
        if np.max(np.abs(pi.sum(axis=1) - rho)) < tolerance:
            full = np.zeros_like(costs)
            full[active] = correct_marginals(pi, rho, cols)
            return full
    raise RuntimeError("Fixed-lambda reference did not converge")


def token_distribution(p, table, result, column=None):
    """Equation (5); no token outside the original support gains mass."""
    p = probability_vector(p)
    pi = result.coupling
    rho = block_probabilities(p, table.partition, pi.shape[0])
    j = table.column if column is None else column
    factor = np.divide(pi.shape[1] * pi[:, j], rho, out=np.zeros_like(rho), where=rho > 0)
    q = p * factor[table.partition]
    if not np.isclose(q.sum(), 1, rtol=0, atol=1e-9):
        raise ArithmeticError("Marginal correction failed to produce a probability law")
    return q / q.sum()


def embed(p, context, key, config, beta, **solver_options):
    p = probability_vector(p)
    table = keyed_table(len(p), context, key, config)
    rho = block_probabilities(p, table.partition, config.blocks)
    result = solve_coupling(rho, table.costs, float(entropy(p)), beta, **solver_options)
    return token_distribution(p, table, result), result, table


def gumbel_score(z):
    """Stable -log(1 - exp(-exp(-z))), including extreme inputs."""
    z = np.asarray(z, dtype=float)
    y = np.zeros_like(z)
    high = z > 30
    middle = (z >= -7) & ~high
    y[high] = z[high]
    y[middle] = -np.log(-np.expm1(-np.exp(-z[middle])))
    return y


@dataclass
class DetectionResult:
    n_scored: int
    statistic: float
    p_value: float
    threshold: float | None
    alpha: float
    detected: bool
    repeated_contexts: int
    skipped_without_context: int
    positions: list[int]
    scores: list[float]


def detect(tokens, *, vocab_size, key, config, prompt_tokens=None, alpha=0.01):
    """Model-free detector. Supply token IDs, or tokenize with the generating tokenizer.

    prompt_tokens=None: the first L supplied tokens are context only.
    prompt_tokens=[]: explicitly known empty prefix; initial short windows are valid.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    tokens = [int(x) for x in tokens]
    prompt = [] if prompt_tokens is None else [int(x) for x in prompt_tokens]
    if any(x < 0 or x >= vocab_size for x in prompt + tokens):
        raise ValueError("Token ID outside the configured vocabulary")
    history = prompt.copy()
    seen = set()
    scores, positions = [], []
    repeated = skipped = 0
    for i, token in enumerate(tokens):
        context = tuple(history[-config.context_width :])
        eligible = prompt_tokens is not None or len(history) >= config.context_width
        if not eligible:
            skipped += 1
        elif context in seen:
            repeated += 1
        else:
            seen.add(context)
            table = keyed_table(vocab_size, context, key, config)
            z = table.gumbels[table.partition[token], table.column]
            scores.append(float(gumbel_score(z)))
            positions.append(i)
        history.append(token)
    n = len(scores)
    statistic = math.fsum(scores)
    threshold = float(gamma.isf(alpha, a=n)) if n else None
    p_value = float(gamma.sf(statistic, a=n)) if n else 1.0
    return DetectionResult(n, statistic, p_value, threshold, alpha,
                           bool(n and statistic > threshold), repeated, skipped, positions, scores)
