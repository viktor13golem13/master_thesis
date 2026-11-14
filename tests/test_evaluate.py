import numpy as np

from thesis.evaluate import equal_weights, evaluate_portfolio, portfolio_returns
from thesis.metrics import all_metrics

RETURNS_BY_YEAR = {
    2018: np.array([[0.01, 0.02, 0.03], [0.00, 0.04, -0.02]]),   # 2 days, 3 bonds
    2019: np.array([[0.05, -0.01, 0.00]]),                       # 1 day
}


def test_equal_weights():
    assert np.allclose(equal_weights(np.array([2, 0]), 4), [0.5, 0, 0.5, 0])


def test_portfolio_returns_of_equal_weights_average_the_bonds_held_each_year():
    weights_by_year = {2018: equal_weights(np.array([2, 0]), 3), 2019: equal_weights(np.array([1, 0]), 3)}
    expected = [
        (0.03 + 0.01) / 2,      # 2018, day 1: bonds 2 and 0
        (-0.02 + 0.00) / 2,     # 2018, day 2
        (-0.01 + 0.05) / 2,     # 2019: bonds 1 and 0
    ]
    assert np.allclose(portfolio_returns(RETURNS_BY_YEAR, weights_by_year), expected)


def test_portfolio_returns_with_unequal_weights():
    weights_by_year = {2018: np.array([0.25, 0.0, 0.75])}
    assert np.allclose(portfolio_returns(RETURNS_BY_YEAR, weights_by_year), [0.025, -0.015])


def test_evaluate_portfolio_scores_the_holding_years_only():
    weights_by_year = {2018: equal_weights(np.array([1]), 3)}
    rf_by_year = {2018: np.array([0.001, 0.001]), 2019: np.array([0.002])}
    result = evaluate_portfolio(RETURNS_BY_YEAR, rf_by_year, weights_by_year)
    expected = all_metrics(np.array([0.02, 0.04]), np.array([0.001, 0.001]))
    assert result.keys() == expected.keys()
    assert np.allclose(list(result.values()), list(expected.values()), equal_nan=True)
