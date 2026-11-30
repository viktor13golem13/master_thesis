import math

import numpy as np
import pytest
from scipy.linalg import expm

from thesis.centrality import (
    degree, exponential, exponential_subgraph, katz, katz_min, katz_subgraph,
    nbtw, nbtw_exponential, nbtw_exponential_subgraph, nbtw_matrix, rank_by_centrality, select_weights,
    weighted_nbtw_exponential_subgraph,
)
from thesis.graph import Graph

from tests.helpers import random_weighted_graph


def test_walk_based_centralities_match_direct_formulas():
    A = random_weighted_graph(12, seed=4, loops=True)
    graph = Graph(A, weighted=True)
    rho = np.max(np.abs(np.linalg.eigvalsh(A)))
    one = np.ones(12)

    resolvent = np.linalg.inv(np.eye(12) - 0.5 / rho * A)
    assert np.allclose(katz(graph, 0.5), resolvent @ one)
    assert np.allclose(katz_subgraph(graph, 0.5), np.diag(resolvent))
    assert np.allclose(degree(graph), A @ one)

    # exponentials are divided by e^{0.7 λ_max}, which does not change rankings
    E = expm(0.7 * A) * np.exp(-0.7 * np.linalg.eigvalsh(A).max())
    assert np.allclose(exponential(graph, 0.7), E @ one)
    assert np.allclose(exponential_subgraph(graph, 0.7), np.diag(E))


def test_exponential_does_not_overflow_on_dense_graphs():
    A = np.ones((745, 745)) - np.eye(745)       # ρ = 744: e^744 overflows a float
    assert np.all(np.isfinite(exponential(Graph(A, weighted=True), 1.0)))


def test_katz_min_matches_direct_formula_for_small_rho():
    A = random_weighted_graph(12, seed=9) * 0.3
    rho = np.max(np.abs(np.linalg.eigvalsh(A)))
    alpha = (1 - np.exp(-rho)) / rho
    direct = np.linalg.solve(np.eye(12) - alpha * A, np.ones(12))
    scores = katz_min(Graph(A, weighted=True))
    assert np.allclose(scores / scores.sum(), direct / direct.sum())


def test_katz_min_tends_to_eigenvector_centrality_for_large_rho():
    A = random_weighted_graph(60, seed=10, density=0.9) * 3     # ρ well above 37
    eigenvector = np.abs(np.linalg.eigh(A)[1][:, -1])
    scores = katz_min(Graph(A, weighted=True))
    assert np.all(np.isfinite(scores))
    assert np.array_equal(np.argsort(scores), np.argsort(eigenvector))


def test_graph_without_edges_gives_equal_scores():
    graph = Graph(np.zeros((5, 5)), weighted=True)
    assert np.allclose(katz(graph, 0.5), 1)


# ------------------------------------------------------------------- NBTW

def test_nbtw_matrix_matches_unweighted_closed_form():
    A = (random_weighted_graph(10, seed=5) > 0).astype(float)
    D = np.diag(A.sum(axis=1))
    alpha = 0.2
    closed_form = (np.eye(10) - alpha * A + alpha ** 2 * (D - np.eye(10))) / (1 - alpha ** 2)
    assert np.allclose(nbtw_matrix(A, alpha), closed_form)


def count_nonbacktracking_walks(A, alpha, max_length):
    """Σ_{k <= max_length} α^k P_k, counting walks step by step, remembering the previous node."""
    n = A.shape[0]
    total = np.eye(n) + alpha * A
    # W[s, p, c]: weighted walks of the current length from s, previous node p, now at c
    W = np.einsum("sc,sp->spc", A, np.eye(n))
    for k in range(2, max_length + 1):
        step = np.einsum("spc,cd->scd", W, A)
        step_back = np.einsum("spc,cp->scp", W, A)        # the forbidden move c -> p
        W = step - step_back
        total += alpha ** k * W.sum(axis=1)
    return total


@pytest.mark.parametrize("loops", [False, True])
def test_nbtw_inverse_counts_nonbacktracking_walks(loops):
    A = random_weighted_graph(7, seed=6, loops=loops)
    alpha = 0.3 / np.max(np.abs(np.linalg.eigvalsh(A)))
    counted = count_nonbacktracking_walks(A, alpha, 60)
    assert np.allclose(np.linalg.inv(nbtw_matrix(A, alpha)), counted, atol=1e-10)


@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_nbtw_is_defined_up_to_one_over_rho(loops, seed):
    # α = 0.99 / ρ(A) must still give a positive definite Ψ (Cholesky succeeds)
    # and an inverse without negative entries, as a count of walks must be.
    A = random_weighted_graph(15, seed=seed, loops=loops, density=0.8)
    alpha = 0.99 / np.max(np.abs(np.linalg.eigvalsh(A)))
    np.linalg.cholesky(nbtw_matrix(A, alpha))
    assert np.all(np.linalg.inv(nbtw_matrix(A, alpha)) > -1e-12)
    assert np.all(np.isfinite(nbtw(Graph(A, weighted=True), 0.99)))


# ---------------------------------------------------------------- ranking

def test_ties_are_broken_randomly_not_by_column_order():
    scores = np.array([3.0, 1.0, 1.0 + 1e-15, 1.0, 2.0])
    tails = {tuple(rank_by_centrality(scores, np.random.default_rng(s))[2:]) for s in range(20)}
    assert all(set(tail) == {1, 2, 3} for tail in tails)
    assert len(tails) > 1
    assert list(rank_by_centrality(scores, np.random.default_rng(0))[:2]) == [0, 4]


# ------------------------------------------------------ exponential NBTW

def nonbacktracking_walks_by_length(A, max_length):
    """[p_0(A), p_1(A), ...]: weighted NBTW counts of each length, counted step by step."""
    n = A.shape[0]
    counts = [np.eye(n), A.copy()]
    W = np.einsum("sc,sp->spc", A, np.eye(n))
    for _ in range(2, max_length + 1):
        W = np.einsum("spc,cd->scd", W, A) - np.einsum("spc,cp->scp", W, A)
        counts.append(W.sum(axis=1))
    return counts


@pytest.mark.parametrize("loops", [False, True])
def test_nbtw_exponential_matches_brute_force_walk_count(loops):
    A = (random_weighted_graph(8, seed=11, loops=loops, density=0.5) > 0).astype(float)
    A[7, :] = A[:, 7] = 0
    A[7, 0] = A[0, 7] = 1                                    # node 7 is a leaf
    graph = Graph(A, weighted=False)
    c = max(np.max(np.abs(np.linalg.eigvalsh(A))), 1.0)
    p = nonbacktracking_walks_by_length(A, 60)
    for beta in (0.3, 1.0):
        F = sum(beta ** k * p[k] / math.factorial(k) for k in range(61)) * np.exp(-beta * c)
        assert np.allclose(nbtw_exponential(graph, beta), F.sum(axis=1))
        assert np.allclose(nbtw_exponential_subgraph(graph, beta), np.diag(F))


@pytest.mark.parametrize("loops", [False, True])
def test_weighted_nbtw_exponential_matches_brute_force_walk_count(loops):
    A = random_weighted_graph(8, seed=13, loops=loops, density=0.5)
    A[7, :] = A[:, 7] = 0
    A[7, 0] = A[0, 7] = 0.4                                  # node 7 is a leaf
    graph = Graph(A, weighted=True)
    c = max(graph.spectral_radius, 1.0)
    p = nonbacktracking_walks_by_length(A, 60)
    for beta in (0.3, 1.0):
        F = sum(beta ** k * p[k] / math.factorial(k) for k in range(61)) * np.exp(-beta * c)
        assert np.allclose(nbtw_exponential(graph, beta), F.sum(axis=1))
        assert np.allclose(weighted_nbtw_exponential_subgraph(graph, beta), np.diag(F))


def test_nbtw_exponential_subgraph_is_skipped_on_weighted_graphs():
    graph = Graph(random_weighted_graph(6, seed=12), weighted=True)
    assert nbtw_exponential_subgraph(graph, 0.5) is None


def test_weighted_nbtw_exponential_works_on_dense_graphs():
    A = 13.0 * (np.ones((30, 30)) - np.eye(30))             # ρ = 377, above the densest real graph (365)
    scores = nbtw_exponential(Graph(A, weighted=True), 1.0)
    assert np.all(np.isfinite(scores)) and np.all(scores > 0)


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning", "ignore:invalid value:RuntimeWarning")
def test_weighted_nbtw_exponential_refuses_graphs_too_dense_for_floats():
    A = 13.0 * (np.ones((60, 60)) - np.eye(60))             # ρ = 767: e^767 overflows a float
    with pytest.raises(ValueError, match="too dense"):
        nbtw_exponential(Graph(A, weighted=True), 1.0)


def test_nbtw_exponential_does_not_overflow_on_dense_graphs():
    A = np.ones((300, 300)) - np.eye(300)                     # ρ = 299
    scores = nbtw_exponential(Graph(A, weighted=False), 1.0)
    assert np.all(np.isfinite(scores)) and np.all(scores > 0)


def test_select_weights_without_ties_is_equal_weight_on_m_bonds():
    scores = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
    assert np.allclose(select_weights(scores, "central", 2), [0.5, 0, 0.5, 0, 0])
    assert np.allclose(select_weights(scores, "peripheral", 2), [0, 0.5, 0, 0.5, 0])


def test_select_weights_shares_the_last_places_among_tied_bonds():
    # one bond clearly peripheral, then four tied for the remaining two places
    scores = np.array([9.0, 1.0, 1.0 + 1e-14, 1.0, 1.0, 0.5])
    weights = select_weights(scores, "peripheral", 3)
    assert np.isclose(weights[5], 1 / 3)
    assert np.allclose(weights[1:5], 2 / (3 * 4))
    assert weights[0] == 0 and np.isclose(weights.sum(), 1)
