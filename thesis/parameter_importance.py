"""
Step 11 — Which settings matter? (training years only)

For a setting P of the grid (matrix, weighting, ..., m), the strategies are
put in groups in which only P differs and every other setting is the same.
In each group, every value of P gets a score (the SR_Lo of its strategy; for
the centrality, the mean over its parameter alpha), taken relative to the
group's mean. From these differences:

  effect       their average per value of P: how much better or worse than
               the alternatives the value is, all else equal
  size         their root mean square: how much SR_Lo typically changes when
               only P changes (0: P never matters)
  consistency  share of that variation the effects alone explain (1: every
               group shows the same pattern; 0: no pattern, the direction
               depends on the other settings)
  ties         share of groups in which every value of P scores the same
  best wins    share of groups in which the value with the largest effect is
               strictly the best
  interaction  the other setting Q whose values explain most of the rest of
               the variation, when the effects of P are taken per value of Q
  years        in how many holding years the value with the largest effect
               over the whole period also has the largest effect in that
               year alone (each year's SR_Lo)
  lift         share of each value among the best 1% of strategies divided by
               its share among all strategies

Hutter, Hoos & Leyton-Brown (2014, "An efficient approach for assessing
hyperparameter importance") measure importance with the same idea
(functional ANOVA). Here every combination was evaluated, so the effects are
plain averages over the groups.

parameter_importance is the entry point; the functions below it follow the
order in which it uses them.
"""
import numpy as np
import pandas as pd

from thesis.metrics import LO_LAGS, TRADING_DAYS_PER_YEAR

SETTINGS = ["matrix", "weighting", "shrink", "sign", "loops", "weighted", "threshold",
            "centrality", "alpha", "selection", "m"]
NO_ALPHA = -1.0          # alpha of measures without a parameter (degree, Katz-min, betweenness)
TOP_SHARE = 0.01
TIE_TOLERANCE = 1e-12


def parameter_importance(results: pd.DataFrame, years: list[int], settings: list[str] = SETTINGS) -> pd.DataFrame:
    """
    One row per setting with the measures described above. results holds the
    graph strategies with their settings, SR_Lo and one column SR_Lo_<year>
    per holding year.
    """
    results = results.assign(alpha=results["alpha"].fillna(NO_ALPHA))
    top = results.nlargest(int(len(results) * TOP_SHARE), "SR_Lo")
    rows = []
    for setting in settings:
        table = group_scores(results, setting, "SR_Lo", settings)
        differences = table.sub(table.mean(axis=1), axis=0).stack()
        effect = differences.groupby(level=setting).mean().sort_values(ascending=False)
        best = effect.index[0]
        mean_square = float((differences ** 2).mean())
        interaction, interaction_share = strongest_interaction(differences, setting, settings, mean_square)
        lift = top[setting].value_counts(normalize=True) / results[setting].value_counts(normalize=True)
        rows.append({
            "setting": setting,
            "values": table.shape[1],
            "groups": len(table),
            "size": np.sqrt(mean_square),
            "consistency": explained(differences, [setting]) / mean_square if mean_square > 0 else np.nan,
            "ties": float((table.max(axis=1) - table.min(axis=1) <= TIE_TOLERANCE).mean()),
            "best": best,
            "best wins": best_wins(table, best),
            "years": sum(yearly_best(results, setting, year, settings) == best for year in years),
            "interaction": interaction,
            "interaction share": interaction_share,
            "effects": effect.to_dict(),
            "lift": lift.reindex(effect.index).fillna(0.0).to_dict(),
        })
    return pd.DataFrame(rows).set_index("setting")


def group_scores(results: pd.DataFrame, setting: str, score: str, settings: list[str] = SETTINGS) -> pd.DataFrame:
    """
    Groups (rows, all other settings equal) by values of setting (columns):
    the mean score. Only groups with at least two values of setting. For the
    centrality, alpha is not held equal: it means something else per measure.
    """
    others = [s for s in settings if s != setting and not (setting == "centrality" and s == "alpha")]
    table = results.groupby(others + [setting])[score].mean().unstack(setting)
    table = table[table.notna().sum(axis=1) >= 2]
    return table.dropna(axis=1, how="all")


def strongest_interaction(differences: pd.Series, setting: str, settings: list[str],
                          mean_square: float) -> tuple[str, float]:
    """The other setting whose values, together with setting, explain most beyond the effects alone, and that extra share."""
    if not mean_square > 0:
        return "", 0.0
    main = explained(differences, [setting])
    extra = {other: (explained(differences, [other, setting]) - main) / mean_square
             for other in settings if other in differences.index.names and other != setting}
    other = max(extra, key=extra.get)
    return other, extra[other]


def explained(differences: pd.Series, levels: list[str]) -> float:
    """Mean square of the differences that their averages per combination of the given levels explain."""
    groups = differences.groupby(level=levels).agg(["mean", "size"])
    return float((groups["mean"] ** 2 * groups["size"]).sum() / len(differences))


def best_wins(table: pd.DataFrame, best) -> float:
    """Share of the groups containing best in which best scores strictly higher than every other value."""
    present = table[table[best].notna()]
    return float((present[best] > present.drop(columns=best).max(axis=1)).mean())


def yearly_best(results: pd.DataFrame, setting: str, year: int, settings: list[str]):
    """The value of setting with the largest effect on that year's SR_Lo."""
    table = group_scores(results, setting, f"SR_Lo_{year}", settings)
    differences = table.sub(table.mean(axis=1), axis=0).stack()
    return differences.groupby(level=setting).mean().idxmax()


def effects_by(results: pd.DataFrame, setting: str, other: str, settings: list[str] = SETTINGS) -> pd.DataFrame:
    """The effects of setting separately per value of other (rows: values of other)."""
    results = results.assign(alpha=results["alpha"].fillna(NO_ALPHA))
    table = group_scores(results, setting, "SR_Lo", settings)
    differences = table.sub(table.mean(axis=1), axis=0).stack()
    return differences.groupby(level=[other, setting]).mean().unstack(setting)


# --------------------------------------------- SR_Lo of every portfolio per year

def yearly_sharpe_lo(strategy_returns: np.ndarray, risk_free: np.ndarray, day_years: np.ndarray,
                     chunk: int = 20_000) -> dict[int, np.ndarray]:
    """
    SR_Lo (metrics.sharpe_ratio_lo) of every column of strategy_returns
    (days x portfolios) within each year: year -> one value per portfolio.
    """
    by_year = {}
    for year in np.unique(day_years):
        days = day_years == year
        rf = risk_free[days]
        by_year[int(year)] = np.concatenate([
            _sharpe_lo_columns(np.asarray(strategy_returns[days, start:start + chunk], dtype=float), rf)
            for start in range(0, strategy_returns.shape[1], chunk)
        ])
    return by_year


def _sharpe_lo_columns(returns: np.ndarray, rf: np.ndarray) -> np.ndarray:
    """metrics.sharpe_ratio_lo for every column at once."""
    x = returns - returns.mean(axis=0)
    s0 = np.einsum("ij,ij->j", x, x)
    q = TRADING_DAYS_PER_YEAR
    with np.errstate(invalid="ignore", divide="ignore"):
        correction = 1.0 + sum(2 * (1 - k / q) * np.einsum("ij,ij->j", x[k:], x[:-k]) / s0
                               for k in range(1, LO_LAGS + 1))
        sd = returns.std(axis=0, ddof=1) * np.sqrt(q) * np.sqrt(np.where(correction < 0, np.nan, correction))
        sharpe = (returns - rf[:, None]).mean(axis=0) * q / sd
    return np.where(sd > 0, sharpe, np.nan)
