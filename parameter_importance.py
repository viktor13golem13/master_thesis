"""
Which settings of the grid matter? (training years only; see thesis.parameter_importance)

    .venv/bin/python parameter_importance.py      (after main.py)

Prints one row per setting, the effect of every value, and how the gap
between peripheral and central bonds depends on each other setting. Writes
the per-setting table to config.IMPORTANCE_RESULTS_PATH.
"""
import numpy as np
import pandas as pd

from thesis import config
from thesis.data import daily_returns, load_dataset, split_by_year
from thesis.parameter_importance import SETTINGS, effects_by, parameter_importance, yearly_sharpe_lo


def main():
    results = pd.read_parquet(config.TRAIN_RESULTS_PATH)
    results = results[results["matrix"].notna()].copy()          # graph strategies; the simple rules have no settings
    years = add_yearly_sharpe(results)

    table = parameter_importance(results, years)
    table.to_csv(config.IMPORTANCE_RESULTS_PATH)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(f"\nWhich settings matter ({config.RETURNS}; SR_Lo, holding years {years[0]}-{years[-1]}, "
          f"{len(results)} graph strategies)\n")
    summary = table.drop(columns=["effects", "lift"]).sort_values("size", ascending=False)
    print(summary.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nEffect of every value on SR_Lo, all else equal (lift: share among the best 1% / share overall)")
    for setting in summary.index:
        row = table.loc[setting]
        print(f"  {setting}: " + ", ".join(f"{value} {effect:+.3f} (lift {row['lift'][value]:.1f})"
                                           for value, effect in row["effects"].items()))

    print("\nPeripheral minus central SR_Lo, all else equal, per value of each other setting")
    for other in SETTINGS:
        if other == "selection":
            continue
        by_value = effects_by(results, "selection", other)
        gap = (by_value["peripheral"] - by_value["central"]).round(3)
        print(f"  {other}: " + ", ".join(f"{value} {g:+.3f}" for value, g in gap.items()))


def add_yearly_sharpe(results: pd.DataFrame) -> list[int]:
    """Add the SR_Lo of each strategy within each holding year (columns SR_Lo_<year>); returns the years."""
    dataset = load_dataset()
    returns = daily_returns(dataset.train)
    rf_returns = daily_returns(dataset.risk_free).loc[returns.index]
    years = sorted(set(returns.index.year))[1:]
    risk_free = np.concatenate(list(split_by_year(rf_returns, years).values()))
    day_years = np.concatenate([np.full(len(split_by_year(rf_returns, [y])[y]), y) for y in years])

    strategy_returns = np.load(config.STRATEGY_RETURNS_PATH, mmap_mode="r")
    by_year = yearly_sharpe_lo(strategy_returns, risk_free, day_years)
    for year, sharpe in by_year.items():
        results[f"SR_Lo_{year}"] = sharpe[results["series"].to_numpy()]
    return years


if __name__ == "__main__":
    main()
