"""
Step 4 — How central is each bond in the graph? (paper, Sec. 2.1)

Every centrality has the same form:

    centrality(graph, parameter) -> scores, one per node (higher = more central)

or None if the measure is skipped for that kind of graph (the NBTW
exponential subgraph centrality on weighted graphs, too slow for the grid).

The parameter is a fraction of the measure's largest allowed parameter
(α / α_max), as the paper reports it, or None for parameter-free measures.
config.CENTRALITIES lists which (function, parameter) pairs are tried.

Most measures count walks through the graph — sequences of edges — with
longer walks counting less:
    Katz          all walks from a node, a walk of length k weighted α^k
    exponential   the same with weight β^k / k!
    subgraph      only closed walks (returning to the node itself)
    NBTW          only nonbacktracking walks (never going straight back i -> j -> i)
"""
import numpy as np
import igraph as ig
from scipy.linalg import cho_factor, cho_solve, expm
from scipy.sparse import csr_matrix

from thesis.graph import Graph


# ----------------------------------------------------------- simple measures

def degree(graph: Graph, parameter=None) -> np.ndarray:
    """Sum of a node's edge weights (number of edges if unweighted) (Sec. 2.1.1)."""
    return graph.A.sum(axis=1)


def betweenness(graph: Graph, parameter=None) -> np.ndarray:
    """
    How often a node lies on the shortest path between two other nodes
    (Sec. 2.1.10). Loops are ignored. In a weighted graph an edge's length is
    1 / weight, so strongly correlated bonds are close; in an unweighted
    graph every edge has length 1.
    """
    i, j = np.nonzero(np.triu(graph.A, k=1))
    network = ig.Graph(n=graph.n_nodes, edges=np.column_stack([i, j]).tolist())
    lengths = (1.0 / graph.A[i, j]).tolist() if graph.weighted else None
    return np.asarray(network.betweenness(weights=lengths))


# ------------------------------------------------------------------- Katz

def katz(graph: Graph, fraction: float) -> np.ndarray:
    """
    Katz centrality (I - αA)⁻¹·1 with α = fraction / ρ(A) (Sec. 2.1.2).
    Small α approaches degree, α near 1/ρ approaches eigenvector centrality.
    """
    if not graph.has_edges:
        return np.ones(graph.n_nodes)
    alpha = fraction / graph.spectral_radius
    return graph.row_sums_of(lambda lam: 1.0 / (1.0 - alpha * lam))


def katz_subgraph(graph: Graph, fraction: float) -> np.ndarray:
    """Katz subgraph centrality diag (I - αA)⁻¹, closed walks only (Sec. 2.1.3)."""
    if not graph.has_edges:
        return np.ones(graph.n_nodes)
    alpha = fraction / graph.spectral_radius
    return graph.diagonal_of(lambda lam: 1.0 / (1.0 - alpha * lam))


def katz_min(graph: Graph, parameter=None) -> np.ndarray:
    """
    Katz centrality with α = (1 - e^{-ρ}) / ρ, the value whose ranking is
    closest to exponential centrality (Sec. 3.4, Aprahamian et al. 2016).

    Then 1 - αλ = (ρ - λ)/ρ + (λ/ρ)·e^{-ρ}. For ρ above about 37, e^{-ρ}
    rounds to 0 and 1 - αρ would become exactly 0, so the denominator is
    multiplied by e^{ρ} (capped to stay finite). That rescales every score
    by the same factor and leaves the ranking unchanged.
    """
    if not graph.has_edges:
        return np.ones(graph.n_nodes)
    rho = graph.spectral_radius
    return graph.row_sums_of(
        lambda lam: 1.0 / ((rho - lam) / rho * np.exp(min(rho, 700.0)) + lam / rho)
    )


# ------------------------------------------------------------ exponential

def exponential(graph: Graph, beta: float) -> np.ndarray:
    """
    Exponential centrality e^{βA}·1 (Sec. 2.1.4).

    Computed as e^{β(A - λ_max I)}·1, which divides every score by the same
    number e^{βλ_max}: the ranking is unchanged, but nothing overflows on
    dense graphs, where λ_max can be in the hundreds.
    """
    lam_max = graph.eigendecomposition[0].max()
    return graph.row_sums_of(lambda lam: np.exp(beta * (lam - lam_max)))


def exponential_subgraph(graph: Graph, beta: float) -> np.ndarray:
    """Exponential subgraph centrality diag e^{βA}, closed walks only (Sec. 2.1.5)."""
    lam_max = graph.eigendecomposition[0].max()
    return graph.diagonal_of(lambda lam: np.exp(beta * (lam - lam_max)))


# ------------------------------------------------------------------- NBTW

def nbtw(graph: Graph, fraction: float) -> np.ndarray:
    """
    NBTW centrality Ψ(α)⁻¹·1 with α = fraction / ρ(A) (Sec. 2.1.6).

    The paper takes α as a fraction of μ, the largest α for which the NBTW walk
    count converges; finding μ needs a search. Here α is a fraction of 1/ρ(A),
    as for Katz, which is always valid: nonbacktracking walks are a subset of
    all walks, so their count converges whenever Σ αᵏAᵏ does, and Ψ(α) stays
    positive definite (it is I at α = 0 and never singular before μ > 1/ρ(A)).
    Ψ is factorised with Cholesky, the fastest method for such matrices.
    """
    if not graph.has_edges:
        return np.ones(graph.n_nodes)
    psi = cho_factor(nbtw_matrix(graph.A, fraction / graph.spectral_radius))
    return cho_solve(psi, np.ones(graph.n_nodes))


def nbtw_subgraph(graph: Graph, fraction: float) -> np.ndarray:
    """NBTW subgraph centrality diag Ψ(α)⁻¹, closed walks only, α = fraction / ρ(A) (Sec. 2.1.7)."""
    if not graph.has_edges:
        return np.ones(graph.n_nodes)
    psi = cho_factor(nbtw_matrix(graph.A, fraction / graph.spectral_radius))
    return np.diag(cho_solve(psi, np.eye(graph.n_nodes)))


def nbtw_matrix(A: np.ndarray, alpha: float) -> np.ndarray:
    """
    Ψ(α) of Theorem 2.1 for an undirected, weighted graph, possibly with loops:

        Ψ_ii = 1 + Σ_j α²A_ij² / (1 - α²A_ij²) - αA_ii / (1 - α²A_ii²)
        Ψ_ij = -αA_ij / (1 - α²A_ij²)                         (i ≠ j)

    Its inverse counts nonbacktracking walks: Ψ(α)⁻¹ = Σ_k α^k P_k, where
    (P_k)_ij is the weighted number of such walks of length k from i to j.
    """
    aA = alpha * A
    denom = 1.0 - aA ** 2
    Psi = -aA / denom
    Psi[np.diag_indices_from(Psi)] += 1.0 + (aA ** 2 / denom).sum(axis=1)
    return Psi


# ------------------------------------------------------ exponential NBTW

# NBTW exponential centralities are computed for β = step, 2·step, ...,
# 1.0 in one go (see _nbtw_exponential_by_beta), so every β must be a
# multiple of this step.
NBTW_EXPONENTIAL_STEP = 0.1


def nbtw_exponential(graph: Graph, beta: float) -> np.ndarray:
    """
    NBTW exponential centrality Σ_k β^k p_k(A) / k! · 1 (Sec. 2.1.8).

    Unweighted graphs use the n-level formula (_nbtw_exponential_by_beta),
    weighted graphs the edge-level one (_weighted_nbtw_exponential_by_beta).
    """
    if graph.weighted:
        by_beta = graph.cached("weighted_nbtw_exponential",
                               lambda: _weighted_nbtw_exponential_by_beta(graph.A, graph.spectral_radius))
        return by_beta[_beta_index(beta)]
    return _nbtw_exponential_matrix(graph, beta).sum(axis=1)


def nbtw_exponential_subgraph(graph: Graph, beta: float) -> np.ndarray | None:
    """
    NBTW exponential subgraph centrality diag Σ_k β^k p_k(A) / k! (Sec. 2.1.9).

    Returns None for weighted graphs, so the grid search skips them: the
    exact weighted version (weighted_nbtw_exponential_subgraph) costs about
    n times as much as nbtw_exponential, over 1000 hours for the grid.
    """
    if graph.weighted:
        return None
    return np.diag(_nbtw_exponential_matrix(graph, beta)).copy()


def weighted_nbtw_exponential_subgraph(graph: Graph, beta: float) -> np.ndarray:
    """
    diag Σ_k β^k p_k(A) / k! on a weighted graph, divided by e^{βc} like
    the other NBTW exponentials. Exact but slow (a few minutes for one
    sparse graph of 745 bonds), so not part of the grid search.
    """
    n = graph.A.shape[0]
    diagonal = np.empty(n)
    for first in range(0, n, 64):           # 64 nodes at a time, to limit memory
        nodes = np.arange(first, min(first + 64, n))
        F_columns = _weighted_nbtw_exponential_times(graph.A, graph.spectral_radius,
                                                     np.eye(n)[:, nodes], [beta])[0]
        diagonal[nodes] = F_columns[nodes, np.arange(len(nodes))]
    return diagonal


def _beta_index(beta: float) -> int:
    """k such that β = k·step."""
    k = int(round(beta / NBTW_EXPONENTIAL_STEP))
    if not np.isclose(k * NBTW_EXPONENTIAL_STEP, beta):
        raise ValueError(f"beta={beta} is not a multiple of {NBTW_EXPONENTIAL_STEP}")
    return k


def _nbtw_exponential_matrix(graph: Graph, beta: float) -> np.ndarray:
    """e^{-βc} F(β) from _nbtw_exponential_by_beta (unweighted graphs)."""
    by_beta = graph.cached("nbtw_exponential",
                           lambda: _nbtw_exponential_by_beta(graph.A, graph.spectral_radius))
    return by_beta[_beta_index(beta)]


def _nbtw_exponential_by_beta(A: np.ndarray, rho: float) -> dict[int, np.ndarray]:
    """
    F(β) = Σ_k β^k p_k(A) / k! for β = k·step, k = 1, ..., 10, each divided
    by e^{βc} (c = max(ρ(A), 1)) so nothing overflows; rankings are unchanged.

    Unweighted graphs only. Arrigo, Grindrod, Higham & Noferini (2018,
    Thm 2.1): with D = diag(A²) and the 2n x 2n matrix Y = [0 I; I-D A],

        F(β) = I + β [I 0] ψ₁(βY) P_1,     P_1 = [p₁; p₂] = [A; A² - D],   ψ₁(z) = (e^z - 1)/z.

    ψ₁ is obtained from one matrix exponential (Saad 1992):

        exp([β(Y - cI)  P_1; 0  -βcI]) = [e^{β(Y-cI)}  e^{-βc} ψ₁(βY) P_1; 0  e^{-βc} I].

    That exponential is computed once for β = step and raised to the powers
    k = 2, ..., 10 by repeated multiplication, using the block structure.
    The formula also holds with loops (D then counts the loop); the tests
    check it against a brute-force count of nonbacktracking walks.
    """
    n = A.shape[0]
    h = NBTW_EXPONENTIAL_STEP
    c = max(rho, 1.0)
    I = np.eye(n)
    D = np.diag(np.diag(A @ A))
    Y = np.block([[np.zeros((n, n)), I], [I - D, A]])
    P_1 = np.vstack([A, A @ A - D])         # [p₁; p₂], the first two NBTW counts

    augmented = np.zeros((3 * n, 3 * n))
    augmented[:2 * n, :2 * n] = h * (Y - c * np.eye(2 * n))
    augmented[:2 * n, 2 * n:] = P_1
    augmented[2 * n:, 2 * n:] = -h * c * I
    step = expm(augmented)
    E1, T1, e1 = step[:2 * n, :2 * n], step[:2 * n, 2 * n:], np.exp(-h * c)

    # exp(k·augmented) = exp(augmented)^k = [E_k T_k; 0 e1^k I]. Only the
    # top-right block T_k is needed, and multiplying exp(augmented) by
    # exp((k-1)·augmented) gives T_k = E1·T_{k-1} + T1·e1^(k-1). T_k is k times
    # the block needed for β = k·h, because it is linear in P_1.
    result = {}
    T = T1
    for k in range(1, int(round(1.0 / h)) + 1):
        if k > 1:
            T = E1 @ T + T1 * e1 ** (k - 1)
        result[k] = np.exp(-k * h * c) * I + h * T[:n]      # = e^{-βc} F(β)
    return result


def _weighted_nbtw_exponential_by_beta(A: np.ndarray, rho: float) -> dict[int, np.ndarray]:
    """e^{-βc} F(β)·1 for β = k·step, k = 1, ..., 10, on any graph (see _weighted_nbtw_exponential_times)."""
    n_steps = int(round(1.0 / NBTW_EXPONENTIAL_STEP))
    betas = NBTW_EXPONENTIAL_STEP * np.arange(1, n_steps + 1)
    F_ones = _weighted_nbtw_exponential_times(A, rho, np.ones((A.shape[0], 1)), betas)
    return {k: F_ones[k - 1][:, 0] for k in range(1, n_steps + 1)}


def _weighted_nbtw_exponential_times(A: np.ndarray, rho: float, X: np.ndarray, betas) -> list[np.ndarray]:
    """
    e^{-βc} F(β) X for each β in betas (evenly spaced), with F(β) = Σ_k β^k p_k(A) / k!,
    c = max(ρ(A), 1) and X an n x k block, without forming any n x n or m x m matrix.

    Arrigo, Higham, Noferini & Wood (2024, Thm 4.6) with f = exp, so ∂f = ψ₁:

        F(β) = I + β Lᵀ √Z ψ₁(βV) √Z R,        ψ₁(z) = (e^z - 1)/z,

    on the m directed edges e = (i -> j) with A_ij ≠ 0:
        L, R   m x n,  L_ei = 1 if e starts at i,  R_ej = 1 if e ends at j
        Z      m x m,  diagonal, Z_ee = A_ij, the weight of e
        V      m x m,  V_ef = √(Z_ee Z_ff) if f follows e without going back
               (e = i -> j, f = j -> l, l ≠ i); only products V y are computed.
    Read from right to left, every step costs O(m) except ψ₁ (see _psi1_times).
    """
    n = A.shape[0]
    src, dst = np.nonzero(A)                                  # edge e = src[e] -> dst[e], in row order
    m = len(src)
    c = max(rho, 1.0)
    if m == 0:
        return [np.exp(-beta * c) * X for beta in betas]
    sqrt_z = np.sqrt(A[src, dst])[:, None]                    # diagonal of √Z
    reverse = np.searchsorted(src * n + dst, dst * n + src)   # the edge j -> i of each edge i -> j
    Lt = csr_matrix((np.ones(m), (src, np.arange(m))), shape=(n, m))     # Lᵀ: sums edges per start node
    Rt = csr_matrix((np.ones(m), (dst, np.arange(m))), shape=(n, m))     # Rᵀ: sums edges per end node

    def V_times(y):
        # (V y)_(i->j) = √Z_(i->j) (Σ_{f starts at j} √Z_f y_f - √Z_(j->i) y_(j->i)): going back is left out
        s = sqrt_z * y
        return sqrt_z * ((Lt @ s)[dst] - s[reverse])

    # ‖V‖₁, the largest column sum of V: column f = j -> l sums √Z_e √Z_f over
    # the edges e = i -> j that f may follow (all edges ending at j except l -> j)
    norm_V = float(np.max(sqrt_z * ((Rt @ sqrt_z)[src] - sqrt_z[reverse])))

    y1 = X[dst]                                               # R X
    y2 = sqrt_z * y1                                          # √Z R X
    F_times_X = []
    for beta, y3 in zip(betas, _psi1_times(V_times, norm_V, y2, betas, c)):
        y4 = Lt @ (sqrt_z * y3)                               # Lᵀ √Z y3
        F_times_X.append(np.exp(-beta * c) * X + y4)          # e^{-βc} (I + β Lᵀ √Z ψ₁(βV) √Z R) X
    return F_times_X


PSI1_TOLERANCE = 1e-6     # relative error allowed in each bond's NBTW exponential score


def _psi1_times(V_times, norm_V: float, y: np.ndarray, betas, c: float) -> list[np.ndarray]:
    """
    e^{-βc} β ψ₁(βV) y for each β in betas, for an m x k block y, by summing the series

        β ψ₁(βV) y = Σ_j β^{j+1} V^j y / (j+1)!  =  βy + β²Vy/2! + β³V²y/3! + ...

    The vectors t_j = V^j y / (j+1)! are the same for every β, so one pass
    over j gives all betas; each t_j costs one product with V. V and y are
    never negative, so every term is >= 0 and adding them loses no accuracy.

    Stopping rule: the sum stops once everything after t_j is provably below
    PSI1_TOLERANCE times the sum, for every β and column. Two bounds, either
    is enough. Both say that the next term of β is at most r times the last
    one added, with r only falling as j grows, so once r < 1 the rest is at
    most (last term) · r / (1 - r):
      - entrywise: V t_j <= λ t_j entry by entry, λ = max_e (V t_j)_e / (t_j)_e,
        so V^i t_j <= λ^i t_j as V >= 0, and r = βλ / (j+2). This holds for
        every bond separately and is the one that usually stops the sum.
      - in 1-norm: r = β‖V‖₁ / (j+2), for the column total. Needed when
        λ is infinite (an entry of t_j is 0 but not of V t_j, e.g. on a path).

    The terms grow to about e^{βρ(V)} before they shrink. That overflows a
    float only when ρ is around 700 or more (the densest graph here has
    ρ(A) = 365); such graphs raise a ValueError.
    """
    betas = np.asarray(betas, dtype=float)
    term = y                                                  # t_0 = y / 1!
    V_term = V_times(term)
    power = betas.copy()                                      # β^{j+1}
    sums = [beta * y for beta in betas]
    sum_norms = np.outer(betas, np.abs(y).sum(axis=0))        # ‖sum‖₁ per β and column
    j = 0
    while True:
        j += 1
        term = V_term / (j + 1)                               # t_j = V^j y / (j+1)!
        power = power * betas
        for total, p in zip(sums, power):
            total += p * term
        added = np.outer(power, np.abs(term).sum(axis=0))     # ‖β^{j+1} t_j‖₁ per β and column
        if not np.all(np.isfinite(added)):
            raise ValueError("graph too dense for the NBTW exponential series (overflow)")
        sum_norms += added
        V_term = V_times(term)                                # V t_j: for λ, and for t_{j+1}

        # entrywise bound, every 5th term only (it costs about as much as a
        # term); the largest β first, as it is the last to converge
        if j % 5 == 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = np.where(term > 0, V_term / term, np.where(V_term > 0, np.inf, 0.0))
            r = betas[:, None] * ratios.max(axis=0) / (j + 2)     # per β and column
            if np.all(r < 1) and all(np.all(power[i] * term * (r[i] / (1 - r[i])) <= PSI1_TOLERANCE * sums[i])
                                     for i in np.argsort(-betas)):
                break
        # 1-norm bound
        r = betas[:, None] * norm_V / (j + 2)
        if np.all(r < 1) and np.all(added * r / (1 - r) <= PSI1_TOLERANCE * sum_norms):
            break
    return [np.exp(-beta * c) * total for beta, total in zip(betas, sums)]


# ------------------------------------------------- from scores to a portfolio

def select_weights(scores: np.ndarray, selection: str, m: int) -> np.ndarray:
    """
    Portfolio weights of the m most central ("central") or most peripheral
    ("peripheral") bonds: 1/m each.

    When several bonds tie for the last places (see tie_values), e.g. many
    isolated nodes, those places are split evenly over all tied bonds: with
    k bonds clearly in and t tied, each tied bond gets (m - k) / (m t). This
    is the average portfolio over every random way of breaking the tie, so
    the result does not depend on luck; the portfolio then holds more than
    m bonds.
    """
    values = tie_values(scores)
    if selection == "peripheral":
        values = -values
    elif selection != "central":
        raise ValueError(f"Unknown selection {selection!r}")
    boundary = np.sort(values)[::-1][m - 1]          # value of the m-th best bond
    clearly_in = values > boundary
    tied = values == boundary

    weights = np.zeros(len(scores))
    weights[clearly_in] = 1.0 / m
    weights[tied] = (m - clearly_in.sum()) / (m * tied.sum())
    return weights



def tie_values(scores: np.ndarray) -> np.ndarray:
    """
    The scores rounded so that equal values are ties: scores equal to 10
    significant digits, relative to the largest, count as tied (e.g. isolated
    nodes, which differ only by rounding noise).
    """
    scale = np.max(np.abs(scores))
    return np.round(scores / scale, 10) if scale > 0 else np.zeros_like(scores)


def rank_by_centrality(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Node indices from most to least central, ties (see tie_values) in random
    order. The grid search does not use this (see select_weights);
    the seed check does, to show how much a random tie-break can change.
    """
    return np.lexsort((rng.random(len(scores)), -tie_values(scores)))
