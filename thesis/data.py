"""
Steps 0 and 1 — Build, load and clean the bond index data.

Step 0 rebuilds train.csv and test.csv (train: 2017-2023, test: 2024-2025):
first the local-currency data from the original Datastream downloads (945
FTSE and iBoxx bond indices), then the euro total-return version used by
the analysis, with the library download of 1 December 2026.

Step 1 removes series that are unusable for the analysis. Each rule lists
the series it removes; together they define the investable universe, which
is the same for train and test.

load_sp500 loads the S&P 500 stocks used to compare with the paper on its
own kind of data (main_sp500.py).
"""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from thesis import config


@dataclass
class Dataset:
    train: pd.DataFrame        # euro total-return levels of investable series, indexed by date
    test: pd.DataFrame
    risk_free: pd.Series       # 3-month euro deposit total-return levels, train and test
    benchmark: pd.Series       # Vanguard Total Bond Market ETF, euro total return, same days
    report: pd.DataFrame       # every removed series and the rule that removed it


def daily_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily simple returns (p_t / p_{t-1} - 1); the first day is dropped."""
    return prices.pct_change(fill_method=None).iloc[1:]


def split_by_year(series: pd.DataFrame | pd.Series, years: list[int]) -> dict[int, np.ndarray]:
    """The rows of each requested calendar year, as numpy arrays."""
    return {y: series.loc[series.index.year == y].to_numpy(dtype=float) for y in years}


# -------------------------------- step 0: building train and test in euro

def build_train_test(download: pd.DataFrame, local: pd.DataFrame,
                     returns: str = "euro") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Train and test as total-return levels, and the benchmark.

    download is read_library_download(), local the local-currency data
    (build_local_train_test, train and test joined), returns one of
    "euro", "hedged_free", "hedged" (see config.RETURNS). With the source and
    currency of every series from config.SERIES_SOURCES_PATH (identify_sources):

      euro         source / units of the source's currency per euro
      hedged_free  total return in its own currency ('own'): the '(RI)'
                   download, or else the local data ('~E' is not used)
      hedged       own * euro deposit / deposit of its own currency, i.e. daily
                   own return - its deposit rate + euro deposit rate; only for
                   currencies in config.DEPOSIT_RATES (the others are left out)

    The risk-free series is the euro deposit in all three.
    """
    dates = local.index
    per_euro = exchange_rates(download).reindex(dates)
    deposits = {currency: local[series] for currency, series in config.DEPOSIT_RATES.items()}
    sources = pd.read_csv(config.SERIES_SOURCES_PATH, index_col="series", keep_default_na=False)
    prices = {}
    for series, (request, currency, own_currency) in sources[["request", "currency", "own_currency"]].iterrows():
        own = download[request].reindex(dates) if request.endswith("(RI)") else local[series]
        if returns == "euro":
            source = download[request].reindex(dates) if request else local[series]
            prices[series] = source / per_euro[currency]
        elif returns == "hedged_free":
            prices[series] = own
        elif own_currency in deposits:
            prices[series] = own * deposits["EUR"] / deposits[own_currency]
    prices = pd.DataFrame(prices)
    prices[config.RISK_FREE_SERIES] = local[config.RISK_FREE_SERIES]
    benchmark = download[config.BENCHMARK_REQUEST[returns]].reindex(dates).rename("benchmark")
    if returns == "hedged":
        benchmark = (benchmark * deposits["EUR"] / deposits["USD"]).rename("benchmark")
    train = prices.loc[f"{config.TRAIN_YEARS[0]}-01-01":f"{config.TRAIN_YEARS[1]}-12-31"]
    test = prices.loc[f"{config.TEST_YEARS[0]}-01-01":f"{config.TEST_YEARS[1]}-12-31"]
    return train, test, benchmark


def identify_sources(download: pd.DataFrame, local: pd.DataFrame) -> pd.DataFrame:
    """
    For every series of the local-currency universe (minus config.EXCLUDED_SERIES):
    the download column its euro total return is made from ('request', empty for
    the local data) and the currency of that source.

      - Total-return series whose euro version ('~E') covers the whole period: that
        euro version, as is.
      - Total-return series whose euro version starts later: the local data, in the
        currency that turns it into the euro version where both exist.
      - Former price-only series: the total return in local currency ('(RI)'), in the
        currency that turns it into the euro version. Datastream rounds its euro
        values, which for currencies such as the rupiah are around 0.01, so its own
        euro version of these series loses most daily moves.
      - Pan-Asia indices, which Datastream would not convert: '(RI)' in the currency
        of their name (USD, or THB for the two 'THB Index' series).

    'fit' is matching_currency's distance between the converted source and the euro
    version (0 = they move identically; rounding of the euro version makes it slightly positive).

    'own_currency' is the currency of the series' own total return (used for
    hedging): the source's currency, except for euro versions, where it is found
    the same way from the local data; 'mixed' for multi-currency composites, whose
    local data matches no single currency (distance above config.MIXED_CURRENCY_FIT).
    """
    removed = set(removed_series(local)["series"])
    universe = [c for c in local.columns if c not in removed]
    codes = pd.read_csv(config.CODE_MAP, index_col="column")
    per_euro = exchange_rates(download).reindex(local.index)
    rows = {}
    for series in universe:
        if series in config.EXCLUDED_SERIES:
            continue
        code, price_only = codes.loc[series, "code"], codes.loc[series, "price_only"]
        euro = download.get(f"{code}(RI)~E" if price_only else f"{code}~E")
        if euro is None or euro.isna().all():          # Pan-Asia
            request, currency, fit = f"{code}(RI)", ("THB" if "THB Index" in series else "USD"), np.nan
        elif price_only:
            request = f"{code}(RI)"
            currency, fit = matching_currency(download[request].reindex(local.index), euro.reindex(local.index), per_euro)
        elif euro.reindex(local.index).notna().all():
            request, currency, fit = f"{code}~E", "EUR", 0.0
        else:
            request = ""
            currency, fit = matching_currency(local[series], euro.reindex(local.index), per_euro)
        own_currency = currency
        if request.endswith("~E"):
            own_currency, own_fit = matching_currency(local[series], euro.reindex(local.index), per_euro)
            own_currency = own_currency if own_fit <= config.MIXED_CURRENCY_FIT else "mixed"
        rows[series] = {"request": request, "currency": currency, "fit": fit, "own_currency": own_currency}
    sources = pd.DataFrame.from_dict(rows, orient="index")
    sources.index.name = "series"
    return sources


def matching_currency(source: pd.Series, euro: pd.Series, per_euro: pd.DataFrame) -> tuple[str, float]:
    """The currency c for which source / per_euro[c] moves most like euro, and that distance.

    The two may be on a different base (index value), so the gap log(source / per_euro[c]) - log(euro) is compared
    with its own median: distance = median |gap - median(gap)|, which is 0 for the right currency up to rounding."""
    distance = {}
    for c in per_euro:
        gap = np.log(source / per_euro[c]) - np.log(euro)
        distance[c] = float(np.nanmedian(np.abs(gap - np.nanmedian(gap))))
    best = min(distance, key=distance.get)
    return best, distance[best]


def exchange_rates(download: pd.DataFrame) -> pd.DataFrame:
    """Units of each currency per euro (column 'EUR' is 1), by date."""
    rates = pd.DataFrame({currency: download[code] for currency, code in config.EXCHANGE_RATES.items()})
    rates["EUR"] = 1.0
    return rates


def read_library_download() -> pd.DataFrame:
    """
    The Datastream download of 1 December 2026 as one table: one column per
    request (e.g. 'BMAU10Y(RI)~E' or 'USEURSP'), by date. Each sheet holds the
    requests of the batch with the same name in config.LIBRARY_REQUESTS, in order;
    Datastream's error texts ('$$ER: ...') become NaN. The Pan-Asia requests
    were made twice, with identical results; the first copy is kept.
    """
    batches = {}
    lines = open(config.LIBRARY_REQUESTS, encoding="utf-8").read().splitlines()
    for header, formula in zip(lines, lines[1:]):
        if header.startswith("--- ") and formula.startswith("=DSGRID"):
            batches[header.split()[1]] = re.search(r'"([^"]*)"', formula).group(1).split(",")
    columns = []
    for sheet, table in pd.read_excel(config.LIBRARY_DOWNLOAD, sheet_name=None, index_col=0).items():
        sheet = config.LIBRARY_SHEET_TYPOS.get(sheet.strip(), sheet.strip())
        if sheet in batches:
            requests = batches[sheet]
            table = table.iloc[:, :len(requests)].set_axis(requests, axis=1)
            columns.append(table.apply(pd.to_numeric, errors="coerce"))
    download = pd.concat(columns, axis=1)
    download = download.loc[download.index.notna(), ~download.columns.duplicated()]
    download.index = pd.to_datetime(download.index)
    download.index.name = "Date"
    return download


# ------------------------------------ the local-currency data it starts from

def build_local_train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rebuild the local-currency train and test price levels from the original raw downloads.

    Joins every download, keeps only series with data on every day of
    2017-2025 (and not listed in config.REMOVED_BY_HAND), then splits by year.
    """
    prices = join_raw_files()
    removed = set(series_without_full_history(prices)) | set(config.REMOVED_BY_HAND)
    prices = prices[[c for c in prices.columns if c not in removed]]
    train = prices.loc[f"{config.TRAIN_YEARS[0]}-01-01":f"{config.TRAIN_YEARS[1]}-12-31"]
    test = prices.loc[f"{config.TEST_YEARS[0]}-01-01":f"{config.TEST_YEARS[1]}-12-31"]
    return train, test


def join_raw_files() -> pd.DataFrame:
    """
    All raw downloads side by side, on the union of their dates.

    Datastream writes a column headed '#ERROR' for every series the licence
    could not download ('$$ER: E100, ACCESS DENIED'); those are dropped, as
    is 'Name.1', a second copy of the dates in the later download.
    """
    exports = pd.concat([read_export(path) for path in config.DATASTREAM_EXPORTS], axis=1)
    exports = exports.loc[:, ~exports.columns.str.startswith("#ERROR")]
    later = read_export(config.LATER_EXPORT).drop(columns="Name.1")
    return pd.concat([exports, later], axis=1).sort_index()


def read_export(path: str) -> pd.DataFrame:
    """One raw download: dates in the first column (headed 'Name' or 'Date'), one column per series."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index.name = "Date"
    return prices


def series_without_full_history(prices: pd.DataFrame) -> list[str]:
    """Series with a missing value anywhere between the first train day and the last test day."""
    period = prices.loc[f"{config.TRAIN_YEARS[0]}-01-01":f"{config.TEST_YEARS[1]}-12-31"]
    return list(period.columns[period.isna().any()])


# -------------------------------------------- step 1: loading and cleaning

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


def load_benchmark(dates: pd.DatetimeIndex) -> pd.Series:
    """
    Vanguard Total Bond Market ETF, euro total return, on the given days (the
    paper compares against the S&P 500 index; this is the bond-market analogue).
    """
    return pd.read_csv(config.BENCHMARK_PATH, index_col="Date", parse_dates=True).iloc[:, 0].reindex(dates)
