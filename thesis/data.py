"""
Step 1 — Load and clean the bond index data (main.py and the other analysis scripts).

Loads train.csv and test.csv of the return version in config.RETURNS (built
by build_dataset.py, see thesis.build_data) and removes series that are
unusable for the analysis. Each rule lists the series it removes; together
they define the investable universe, which is the same for train and test.

load_dataset is the entry point; the functions below it follow the order in
which it uses them. load_sp500 loads the S&P 500 stocks used to compare with
the paper on its own kind of data (main_sp500.py). daily_returns and
split_by_year, at the end, are used throughout the analysis.
"""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from thesis import config


@dataclass
class Dataset:
    train: pd.DataFrame        # total-return levels of investable series, indexed by date
    test: pd.DataFrame
    risk_free: pd.Series       # 3-month euro deposit total-return levels, train and test
    benchmark: pd.Series       # Vanguard Total Bond Market ETF, total return, same days
    report: pd.DataFrame       # every removed series and the rule that removed it


def load_dataset(verbose: bool = True) -> Dataset:
    """
    Load train and test prices and remove the unusable series.

    The rules look at train and test together, so both share one fixed
    universe of series.
    """
    train = pd.read_csv(config.TRAIN_PATH, index_col="Date", parse_dates=True)
    test = pd.read_csv(config.TEST_PATH, index_col="Date", parse_dates=True)
    full = pd.concat([train, test])

    report = removed_series(full)
    keep = [c for c in full.columns if c not in set(report["series"])]

    if verbose:
        print(f"Series: {full.shape[1]} raw -> {len(keep)} kept")
        for reason, count in report["reason"].value_counts().items():
            print(f"  removed {count:4d}  {reason}")

    return Dataset(train[keep], test[keep], full[config.RISK_FREE_SERIES],
                   load_benchmark(full.index), report)


def removed_series(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Apply every cleaning rule. A series caught by several rules is reported
    under the first one in CLEANING_RULES.

    Returns a table with columns 'series' and 'reason'.
    """
    reasons = {}
    for reason, rule in CLEANING_RULES.items():
        for series in rule(prices):
            reasons.setdefault(series, reason)
    return pd.DataFrame(list(reasons.items()), columns=["series", "reason"])


def duplicate_series(prices: pd.DataFrame) -> list[str]:
    """Exact copies of an earlier column (left over from merging the raw files)."""
    return list(prices.columns[prices.T.duplicated(keep="first")])


def cash_series(prices: pd.DataFrame) -> list[str]:
    """Money-market indices (T-bills, eurodeposits, monetary rates): not bonds."""
    return [c for c in prices.columns if re.search(config.CASH_PATTERN, c)]


def nonpositive_series(prices: pd.DataFrame) -> list[str]:
    """Series with a price of zero or below (Russian indices were set to 0 in March 2022)."""
    return list(prices.columns[(prices <= 0).any()])


def glitch_series(prices: pd.DataFrame) -> list[str]:
    """
    Series with an impossible one-day move (more than GLITCH_THRESHOLD),
    outside the genuine market events listed in config.REAL_EVENT_WINDOWS.
    """
    returns = daily_returns(prices.where(prices > 0))
    during_real_event = np.zeros(len(returns), dtype=bool)
    for start, end in config.REAL_EVENT_WINDOWS:
        during_real_event |= (returns.index >= start) & (returns.index <= end)
    glitches = returns.abs().gt(config.GLITCH_THRESHOLD) & ~during_real_event[:, None]
    return list(prices.columns[glitches.any()])


def stale_series(prices: pd.DataFrame) -> list[str]:
    """Series whose price did not change on more than STALE_THRESHOLD of the days of some year."""
    returns = daily_returns(prices.where(prices > 0))
    zero_fraction = returns.eq(0).groupby(returns.index.year).mean()
    return list(prices.columns[zero_fraction.gt(config.STALE_THRESHOLD).any()])


CLEANING_RULES = {
    "duplicate": duplicate_series,
    "cash": cash_series,
    "nonpositive": nonpositive_series,
    "glitch": glitch_series,
    "stale": stale_series,
}


def load_benchmark(dates: pd.DatetimeIndex) -> pd.Series:
    """
    Vanguard Total Bond Market ETF, total return in the version's terms, on
    the given days (the paper compares against the S&P 500 index; this is
    the bond-market analogue).
    """
    return pd.read_csv(config.BENCHMARK_PATH, index_col="Date", parse_dates=True).iloc[:, 0].reindex(dates)


# ------------------------------------------------------- S&P 500 (main_sp500.py)

def load_sp500(verbose: bool = True) -> Dataset:
    """
    S&P 500 stocks for main_sp500.py (downloaded by download_sp500.py), all in train.

    Only stocks with a price on every day of config.SP500_YEARS are kept,
    with no other cleaning. They are today's index members, so firms that
    left the index are missing (survivorship bias). Prices are put on every
    weekday, holidays repeating the previous price, as in the bond files,
    so a year has 261 days here too.
    """
    prices = pd.read_csv(config.SP500_PRICES_PATH, index_col="Date", parse_dates=True)
    first, last = config.SP500_YEARS
    weekdays = pd.bdate_range(f"{first}-01-01", f"{last}-12-31")
    prices = prices.reindex(prices.index.union(weekdays)).ffill().reindex(weekdays)
    prices.index.name = "Date"

    stocks = prices.columns.drop([config.SP500_INDEX, config.SP500_TBILL])
    keep = [s for s in stocks if prices[s].notna().all()]
    report = pd.DataFrame({"series": [s for s in stocks if s not in keep], "reason": "incomplete"})
    if verbose:
        print(f"Stocks: {len(stocks)} downloaded -> {len(keep)} with data on every day of {first}-{last}")

    # The T-bill yield of day t-1, in percent per year, earned over day t, as a price level
    daily_rate = prices[config.SP500_TBILL].shift(1).fillna(0) / 100 / 261
    risk_free = (1 + daily_rate).cumprod()
    return Dataset(prices[keep], prices[keep].iloc[:0], risk_free, prices[config.SP500_INDEX], report)


# ------------------------------------------------- used throughout the analysis

def daily_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily simple returns (p_t / p_{t-1} - 1); the first day is dropped."""
    return prices.pct_change(fill_method=None).iloc[1:]


def split_by_year(series: pd.DataFrame | pd.Series, years: list[int]) -> dict[int, np.ndarray]:
    """The rows of each requested calendar year, as numpy arrays."""
    return {y: series.loc[series.index.year == y].to_numpy(dtype=float) for y in years}
