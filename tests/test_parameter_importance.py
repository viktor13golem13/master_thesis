import itertools

import numpy as np
import pandas as pd

from thesis.metrics import sharpe_ratio_lo
from thesis.parameter_importance import effects_by, parameter_importance, yearly_sharpe_lo

SETTINGS = ["irrelevant", "better", "depends", "on", "alpha", "centrality"]


def toy_results():
    """
    irrelevant changes nothing; better=True always adds 1; depends adds 0.5 if
    on=1 and subtracts 0.5 if on=0; alpha only exists for centrality 'katz'.
    """
    rng = np.random.default_rng(0)
    base = {}                    # a random score per combination of on, centrality and alpha
    rows = []
    for irrelevant, better, depends, on, (centrality, alpha) in itertools.product(
            [False, True], [False, True], [False, True], [0, 1],
            [("degree", np.nan), ("katz", 0.1), ("katz", 0.2)]):
        score = base.setdefault((on, centrality, alpha), rng.normal())
        score += 1.0 * better + (0.5 if on == 1 else -0.5) * depends
        rows.append(dict(irrelevant=irrelevant, better=better, depends=depends, on=on,
                         centrality=centrality, alpha=alpha, SR_Lo=score))
    results = pd.DataFrame(rows)
    for year in (2018, 2019):
        results[f"SR_Lo_{year}"] = results["SR_Lo"]
    return results


def test_an_irrelevant_setting_ties_everywhere_and_has_size_zero():
    table = parameter_importance(toy_results(), [2018, 2019], SETTINGS)
    assert table.loc["irrelevant", "ties"] == 1.0
    assert table.loc["irrelevant", "size"] == 0.0


def test_a_setting_that_always_helps_wins_every_group_consistently():
    table = parameter_importance(toy_results(), [2018, 2019], SETTINGS)
    row = table.loc["better"]
    assert row["best"] == True and row["best wins"] == 1.0 and row["years"] == 2
    assert np.isclose(row["consistency"], 1.0) and np.isclose(row["effects"][True], 0.5)


def test_a_setting_whose_direction_depends_on_another_is_an_interaction():
    table = parameter_importance(toy_results(), [2018, 2019], SETTINGS)
    row = table.loc["depends"]
    assert np.isclose(row["consistency"], 0.0) and row["interaction"] == "on"
    assert np.isclose(row["interaction share"], 1.0)
    by_on = effects_by(toy_results(), "depends", "on", SETTINGS)
    assert np.isclose(by_on.loc[1, True] - by_on.loc[1, False], 0.5)
    assert np.isclose(by_on.loc[0, True] - by_on.loc[0, False], -0.5)


def test_alpha_is_compared_only_within_a_centrality():
    table = parameter_importance(toy_results(), [2018, 2019], SETTINGS)
    assert table.loc["alpha", "values"] == 2          # katz's two alphas; degree has none to compare


def test_yearly_sharpe_lo_matches_the_metric():
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0002, 0.003, size=(520, 4))
    returns[1:, 0] += 0.5 * returns[:-1, 0]             # autocorrelated, so Lo's correction matters
    rf = np.full(520, 0.00005)
    day_years = np.repeat([2018, 2019], 260)
    by_year = yearly_sharpe_lo(returns, rf, day_years, chunk=3)
    for year in (2018, 2019):
        days = day_years == year
        expected = [sharpe_ratio_lo(returns[days, j], rf[days]) for j in range(4)]
        assert np.allclose(by_year[year], expected)
