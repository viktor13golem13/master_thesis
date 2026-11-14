"""
Step 5 — How would a portfolio have performed? (paper, Sec. 2.2-2.3 and 4)

Walk forward one year at a time: a portfolio chosen with the data of
formation year y is held throughout year y + 1. A portfolio is given by its
weights in each holding year, one per bond and summing to 1, rebalanced
daily, so its return on a day is r_p = xᵀr. Holding m bonds equally means a
weight of 1/m on each (equal_weights). The holding years are chained into
one series of daily returns, which thesis.metrics then scores.

evaluate_portfolio is the entry point; the functions below it follow the
order in which it uses them.
"""
import numpy as np

from thesis.metrics import all_metrics


def evaluate_portfolio(
    returns_by_year: dict[int, np.ndarray],
    rf_by_year: dict[int, np.ndarray],
    weights_by_year: dict[int, np.ndarray],
) -> dict[str, float]:
    """All metrics for one portfolio, measured over the years in weights_by_year."""
    daily = portfolio_returns(returns_by_year, weights_by_year)
    rf = np.concatenate([rf_by_year[year] for year in sorted(weights_by_year)])
    return all_metrics(daily, rf)


def portfolio_returns(returns_by_year: dict[int, np.ndarray], weights_by_year: dict[int, np.ndarray]) -> np.ndarray:
    """
    Daily returns of the portfolio, rebalanced daily (r_p = xᵀr): during year
    y each bond keeps the weight weights_by_year[y]. The years are joined in
    chronological order.
    """
    return np.concatenate([returns_by_year[year] @ weights for year, weights in sorted(weights_by_year.items())])


def equal_weights(bonds: np.ndarray, n_bonds: int) -> np.ndarray:
    """Weights of the portfolio holding the given bonds equally: 1/m on each of the m bonds, 0 elsewhere."""
    weights = np.zeros(n_bonds)
    weights[bonds] = 1.0 / len(bonds)
    return weights
