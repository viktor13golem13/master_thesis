"""
The paper's own setting, as a check of the replication: S&P 500 stocks
(download them first with download_sp500.py), walking forward through
config.SP500_YEARS, with the paper's graph settings only: correlation
matrices with the printed window weighting, with and without shrinkage,
the paper's 8 graph types (no damped ones), every threshold. As in the
paper, there is no held-out test set.

    .venv/bin/python main_sp500.py
"""
import os

# Use one core per worker process (see main.py). Must be set before numpy is imported.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from thesis import config  # noqa: E402
from thesis.data import daily_returns, load_sp500, split_by_year  # noqa: E402
from thesis.evaluate import evaluate_portfolio  # noqa: E402
from thesis.grid_search import all_graph_configs, run_grid_search  # noqa: E402
from thesis.metrics import all_metrics  # noqa: E402

SHOWN_COLUMNS = ["shrink", "sign", "loops", "weighted", "threshold", "centrality", "alpha",
                 "selection", "m", "ER", "SD", "SR", "SR_Lo", "MaxDD"]


def paper_graph_configs():
    return [g for g in all_graph_configs()
            if g.matrix == "correlation" and g.weighting == "paper" and g.graph_type.sign != "damped"]


def main():
    dataset = load_sp500()
    returns = daily_returns(dataset.train)
    rf_returns = daily_returns(dataset.risk_free).loc[returns.index]
    years = sorted(set(returns.index.year))
    formation_years, holding_years = years[:-1], years[1:]

    start = time.time()
    results, strategy_returns = run_grid_search(returns, rf_returns, formation_years,
                                                graph_configs=paper_graph_configs(), processes=config.PROCESSES)
    results.to_parquet(config.SP500_RESULTS_PATH, index=False)
    np.save(config.SP500_STRATEGY_RETURNS_PATH, strategy_returns)
    print(f"\n{len(results)} strategies in {time.time() - start:.0f}s, written to {config.SP500_RESULTS_PATH}")

    # Benchmarks: every stock with equal weight, and the S&P 500 index
    rf_by_year = split_by_year(rf_returns, holding_years)
    n_stocks = returns.shape[1]
    equal_weight = evaluate_portfolio(split_by_year(returns, holding_years), rf_by_year,
                                      {year: np.full(n_stocks, 1 / n_stocks) for year in holding_years})
    index_returns = daily_returns(dataset.benchmark).loc[returns.index]
    index = all_metrics(np.concatenate(list(split_by_year(index_returns, holding_years).values())),
                        np.concatenate(list(rf_by_year.values())))

    pd.set_option("display.width", 250)
    graph = results[results["threshold"].notna()]
    print(f"\nHolding years {holding_years[0]}-{holding_years[-1]}, m = 10, median over graph settings:")
    print(graph[graph["m"] == 10].groupby(["centrality", "selection"])[["ER", "SD", "SR", "MaxDD"]]
          .median().unstack("selection").round(3).to_string())
    print("\nTop 15 strategies:")
    print(results[SHOWN_COLUMNS].head(15).round(4).to_string(index=False))
    print("\nEqual weight, all stocks:", {k: round(v, 4) for k, v in equal_weight.items()})
    print("S&P 500 index:", {k: round(v, 4) for k, v in index.items()})


if __name__ == "__main__":
    main()
