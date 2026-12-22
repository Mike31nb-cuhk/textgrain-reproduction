import itertools

import numpy as np
import pytest
from scipy.stats import gamma

from textgrain.core import (
    KeyedTable, WatermarkConfig, block_probabilities, correct_marginals, coupling_kl,
    detect, embed, entropy, fixed_lambda_coupling, gumbel_score, keyed_table,
    mutual_information, solve_coupling, token_distribution,
)
from textgrain.llm import truncate_distribution
from textgrain.speculative import residual_distribution, verification_probabilities


@pytest.mark.parametrize("blocks,columns,beta", [(1, 4, .2), (8, 1, .2), (8, 4, 0),
                                                (3, 4, .15), (12, 5, .8)])
def test_marginal_and_entropy_identity(blocks, columns, beta):
    p = np.array([.3, .25, .15, .1, .1, .1, 0.0])
    config = WatermarkConfig(blocks, columns, 2)
    _, result, table = embed(p, [0, 1], b"test", config, beta)
    q = np.stack([token_distribution(p, table, result, j) for j in range(columns)], axis=1)
    np.testing.assert_allclose(q.mean(axis=1), p, atol=2e-12, rtol=0)
    np.testing.assert_allclose(q.sum(axis=0), 1, atol=2e-12, rtol=0)
    assert np.all(q[-1] == 0)
    assert result.row_error < 2e-12 and result.column_error < 2e-12
    assert entropy(p) - entropy(q, axis=0).mean() == pytest.approx(result.entropy_loss, abs=2e-12)
    assert mutual_information(q / columns) == pytest.approx(result.entropy_loss, abs=2e-12)
    assert result.entropy_loss <= min(result.block_entropy, np.log(columns)) + 1e-12


def test_zero_entropy_and_invalid_inputs():
    q, r, _ = embed([0, 1, 0], [], b"k", WatermarkConfig(), .5)
    np.testing.assert_array_equal(q, [0, 1, 0])
    assert r.entropy_loss == 0 and r.status == "independent coupling"
    for p in ([.2, .2], [-.2, 1.2], [np.nan, 0]):
        with pytest.raises(ValueError):
            embed(p, [], b"k", WatermarkConfig(), .1)
    with pytest.raises(ValueError):
        solve_coupling([.5, .5], np.ones((2, 2)), 0.0, .1)


def test_marginal_rounding_large_residual_and_zero_cells():
    x = np.array([[.9, 0, 0], [.1, 0, 0], [0, 0, 0]])
    rows, cols = np.array([.2, .3, .5]), np.array([.1, .2, .7])
    fixed = correct_marginals(x, rows, cols)
    np.testing.assert_allclose(fixed.sum(axis=1), rows, atol=1e-15)
    np.testing.assert_allclose(fixed.sum(axis=0), cols, atol=1e-15)
    assert np.all(fixed >= 0)


def test_budget_calibration_and_unattainable_budget_reporting():
    p = np.array([.3, .25, .15, .1, .1, .1])
    _, result, _ = embed(p, [1], b"calibration", WatermarkConfig(3, 4, 2), .1,
                         tolerance=1e-7, max_iterations=1000)
    assert result.converged
    assert abs(result.achieved_beta - result.target_beta) <= 1e-7
    # Balanced columns cannot encode a tiny-probability block deterministically.
    rho = np.array([.999, .001])
    capped = solve_coupling(rho, [[0, -1], [-1, 0]], entropy(rho), 1.0, max_iterations=50)
    assert capped.target_beta < capped.requested_beta
    assert not capped.converged
    assert capped.status == "iteration limit reached"
    assert capped.achieved_beta < capped.target_beta


def test_exact_ot_monotonicity_against_independent_objective():
    rho = np.array([.4, .35, .25])
    costs = np.random.default_rng(31).normal(size=(3, 4))
    losses = []
    # At near-zero lambda, the almost disconnected kernel may need many more
    # than 10,000 scaling steps. Check the converged path in a regular range.
    for lam in [.2, .4, .8, 1, 2, 10]:
        pi = fixed_lambda_coupling(rho, costs, lam)
        loss = coupling_kl(pi, rho)
        losses.append(loss)
        assert np.sum(pi * costs) + lam * loss <= np.sum((rho[:, None] / 4) * costs) + 1e-10
    assert np.all(np.diff(losses) <= 1e-10)
    with pytest.raises(RuntimeError):
        fixed_lambda_coupling(rho, costs, .01, max_iterations=1)


def test_permutation_balance_domain_separation_and_context_reuse():
    cfg = WatermarkConfig(7, 5, 2)
    a = keyed_table(31, [1, 2, 3], b"k", cfg)
    b = keyed_table(31, [2, 3], b"k", cfg)
    np.testing.assert_array_equal(a.partition, b.partition)
    np.testing.assert_array_equal(a.gumbels, b.gumbels)
    assert a.column == b.column
    counts = np.bincount(a.partition, minlength=7)
    assert counts.max() - counts.min() <= 1
    c = keyed_table(31, [2, 4], b"k", cfg)
    assert not np.array_equal(a.gumbels, c.gumbels)
    d = keyed_table(31, [2, 3], b"different", cfg)
    assert not np.array_equal(a.partition, d.partition)


def test_detector_context_deduplication_and_gamma_tail():
    cfg = WatermarkConfig(3, 4, 2)
    result = detect([1, 1, 1, 1, 1], vocab_size=5, key=b"k", config=cfg)
    assert result.n_scored == 1 and result.repeated_contexts == 2
    assert result.skipped_without_context == 2
    assert result.p_value == pytest.approx(np.exp(-result.statistic))
    assert result.threshold == pytest.approx(gamma.isf(.01, 1))
    known = detect([1, 1, 1, 1, 1], vocab_size=5, key=b"k", config=cfg, prompt_tokens=[])
    assert known.n_scored == 3  # (), (1,), (1,1)
    empty = detect([1], vocab_size=5, key=b"k", config=cfg)
    assert empty.n_scored == 0 and empty.p_value == 1 and not empty.detected


def test_score_probability_integral_transform_and_extremes():
    u = np.array([1e-10, .1, .5, .9, 1 - 1e-10])
    z = -np.log(-np.log(u))
    np.testing.assert_allclose(gumbel_score(z), -np.log1p(-u), rtol=2e-7, atol=1e-15)
    assert np.all(np.isfinite(gumbel_score([-1000, 0, 1000])))
    assert gumbel_score(1000) == 1000


def test_nucleus_keeps_crossing_token_and_support():
    p = truncate_distribution(np.log([.4, .3, .2, .1]), top_p=.6)
    np.testing.assert_allclose(p, [4 / 7, 3 / 7, 0, 0])
    np.testing.assert_allclose(truncate_distribution(np.log([.4, .3, .2, .1])), [.4, .3, .2, .1])


@pytest.mark.parametrize("initial", [0, 1, 2])
def test_speculative_law_by_exact_enumeration(initial):
    """Enumerate proposals, verification outcomes and residuals, without MC error.

    Recurse only when an iteration emits one token, then compare the first two
    output tokens to the target Markov chain. Includes disjoint support.
    """
    draft_matrix = np.array([[.8, .2, 0], [.1, .5, .4], [.5, .2, .3]])
    target_matrix = np.array([[.1, .4, .5], [.6, .4, 0], [.2, .3, .5]])
    def laws(prefix, proposed):
        histories = [tuple(prefix) + tuple(proposed[:i]) for i in range(3)]
        return ([draft_matrix[h[-1]] for h in histories[:2]],
                [target_matrix[h[-1]] for h in histories])
    def first_law(prefix):
        return target_matrix[prefix[-1]]
    actual = np.zeros((3, 3))
    total = 0.0
    for proposed in itertools.product(range(3), repeat=2):
        draft, target = laws((initial,), proposed)
        proposal_mass = draft[0][proposed[0]] * draft[1][proposed[1]]
        if proposal_mass == 0:
            continue
        r, h = verification_probabilities(proposed, draft, target)
        for passes in itertools.product([False, True], repeat=2):
            mass = proposal_mass * np.prod([h[i] if passes[i] else 1 - h[i] for i in range(2)])
            if mass <= 0:
                continue
            kept = max([0] + [i + 1 for i, passed in enumerate(passes) if passed])
            extra_law = target[-1] if kept == 2 else residual_distribution(kept, r, draft, target)
            for token, probability in enumerate(extra_law):
                out = tuple(proposed[:kept]) + (token,)
                branch_mass = mass * probability
                total += branch_mass
                if len(out) >= 2:
                    actual[out[:2]] += branch_mass
                else:
                    actual[out[0], :] += branch_mass * first_law((initial,) + out)
    expected = target_matrix[initial, :, None] * target_matrix
    assert total == pytest.approx(1, abs=1e-14)
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
