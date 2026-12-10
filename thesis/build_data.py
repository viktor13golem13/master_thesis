"""
Step 0 — Build the data files the analysis loads (build_dataset.py).

Two Datastream downloads: the old data (train_local.csv, test_local.csv: 945
FTSE and iBoxx bond indices in local currency, from the original exports) and
the new data (the download of 1 December 2026: euro versions, total returns
and exchange rates). Together they give every series as a total return, in
three versions (config.RETURNS): in euro, hedged for free, and hedged at a cost.
Train is 2017-2023, test 2024-2025.

build_dataset is the entry point; the functions below it follow the order
in which it uses them. The old data itself is rebuilt from the raw exports
by build_old_data, at the end.
"""
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from thesis import config
from thesis.data import removed_series

RETURN_VERSIONS = {"euro": "", "hedged_free": "_hedged_free", "hedged": "_hedged"}   # version -> file suffix


def build_dataset() -> None:
    """
    Write config.SERIES_SOURCES_PATH (where every series comes from, and its
    currency) and, for every return version, dataset/train<suffix>.csv,
    test<suffix>.csv and benchmark<suffix>.csv.
    """
    new_data = read_new_data()
    old_data = pd.concat([pd.read_csv(path, index_col="Date", parse_dates=True)
                          for path in (config.OLD_TRAIN_PATH, config.OLD_TEST_PATH)])

    sources = identify_sources(new_data, old_data)
    table = pd.DataFrame([asdict(source) for source in sources.values()], index=list(sources))
    table.rename_axis("series").to_csv(config.SERIES_SOURCES_PATH)
    print(f"{len(sources)} series; currency:", table["currency"].value_counts().to_dict())

    for returns, suffix in RETURN_VERSIONS.items():
        train, test, benchmark = build_train_test(new_data, old_data, sources, returns)
        train.to_csv(f"dataset/train{suffix}.csv")
        test.to_csv(f"dataset/test{suffix}.csv")
        benchmark.to_csv(f"dataset/benchmark{suffix}.csv")


def read_new_data() -> pd.DataFrame:
    """
    The new data (the Datastream download of 1 December 2026) as one table: one column per
    request (e.g. 'BMAU10Y(RI)~E' or 'USEURSP'), by date. Each sheet holds the
    requests of the batch with the same name in config.NEW_DATA_REQUESTS, in order;
    Datastream's error texts ('$$ER: ...') become NaN. The Pan-Asia requests
    were made twice, with identical results; the first copy is kept.
    """
    batches = {}
    lines = open(config.NEW_DATA_REQUESTS, encoding="utf-8").read().splitlines()
    for header, formula in zip(lines, lines[1:]):
        if header.startswith("--- ") and formula.startswith("=DSGRID"):
            batches[header.split()[1]] = re.search(r'"([^"]*)"', formula).group(1).split(",")
    columns = []
    for sheet, table in pd.read_excel(config.NEW_DATA_PATH, sheet_name=None, index_col=0).items():
        sheet = config.NEW_DATA_SHEET_TYPOS.get(sheet.strip(), sheet.strip())
        if sheet in batches:
            requests = batches[sheet]
            table = table.iloc[:, :len(requests)].set_axis(requests, axis=1)
            columns.append(table.apply(pd.to_numeric, errors="coerce"))
    new_data = pd.concat(columns, axis=1)
    new_data = new_data.loc[new_data.index.notna(), ~new_data.columns.duplicated()]
    new_data.index = pd.to_datetime(new_data.index)
    new_data.index.name = "Date"
    return new_data


@dataclass
class Source:
    """Where a series' total return comes from (see identify_sources)."""
    data: str          # "old" or "new": the data holding its total return in its own currency
    column: str        # its column there
    euro_column: str   # its euro version in the new data ('~E'), used as is; "" if column is converted ourselves
    currency: str      # its own currency; "mixed" for multi-currency composites
    fit: float         # matching_currency's distance that found currency (NaN if taken from the name)


def identify_sources(new_data: pd.DataFrame, old_data: pd.DataFrame) -> dict[str, Source]:
    """
    For every series of the old data (minus the series removed_series removes
    and config.EXCLUDED_SERIES), where its total return comes from.

    Its total return in its own currency is
      - in the old data, for series the old data already has as total return;
      - in the new data ('(RI)'), for series the old data has only as price index.

    Its euro version is Datastream's ('~E', euro_column) when that is a total
    return covering the whole period; otherwise we convert its own total return
    with the exchange rate of its currency. Datastream's euro version of the
    former price-only series is never used as is: Datastream rounds its euro
    values, which for currencies such as the rupiah are around 0.01, so it
    loses most daily moves.

    Its currency is the one that turns its own total return into Datastream's
    euro version (matching_currency), on the days both exist. The iBoxx ABF
    Pan-Asia indices have no euro version: their currency comes from their
    name (USD, or THB for the two 'THB Index' series). Series used through
    their euro version whose own total return matches no single currency
    (distance above config.MIXED_CURRENCY_FIT) are multi-currency composites:
    'mixed'.
    """
    removed = set(removed_series(old_data)["series"])
    codes = pd.read_csv(config.CODE_MAP, index_col="column")
    dates = old_data.index
    per_euro = exchange_rates(new_data).reindex(dates)
    sources = {}
    for series in old_data.columns:
        if series in removed or series in config.EXCLUDED_SERIES:
            continue
        code, price_only = codes.loc[series, "code"], codes.loc[series, "price_only"]
        data, column = ("new", f"{code}(RI)") if price_only else ("old", series)
        own = (new_data if data == "new" else old_data)[column].reindex(dates)
        euro_request = f"{code}(RI)~E" if price_only else f"{code}~E"
        euro = new_data.get(euro_request)
        if euro is None or euro.isna().all():          # Pan-Asia
            euro_column, currency, fit = "", ("THB" if "THB Index" in series else "USD"), np.nan
        else:
            euro = euro.reindex(dates)
            euro_column = euro_request if not price_only and euro.notna().all() else ""
            currency, fit = matching_currency(own, euro, per_euro)
            if euro_column and fit > config.MIXED_CURRENCY_FIT:
                currency = "mixed"
        sources[series] = Source(data, column, euro_column, currency, fit)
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


def exchange_rates(new_data: pd.DataFrame) -> pd.DataFrame:
    """Units of each currency per euro (column 'EUR' is 1), by date."""
    rates = pd.DataFrame({currency: new_data[code] for currency, code in config.EXCHANGE_RATES.items()})
    rates["EUR"] = 1.0
    return rates


def build_train_test(new_data: pd.DataFrame, old_data: pd.DataFrame, sources: dict[str, Source],
                     returns: str = "euro") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Train and test as total-return levels, and the benchmark.

    new_data is read_new_data(), old_data the old data (build_old_data, train
    and test joined), sources identify_sources(new_data, old_data), returns one
    of "euro", "hedged_free", "hedged" (see config.RETURNS). With 'own' the
    series' total return in its own currency (data and column of its source):

      euro         its euro version (euro_column) if it has one, else
                   own / units of its currency per euro
      hedged_free  own
      hedged       own * euro deposit / deposit of its currency, i.e. daily
                   own return - its deposit rate + euro deposit rate; only for
                   currencies in config.DEPOSIT_RATES (the others are left out)

    The risk-free series is the euro deposit in all three.
    """
    dates = old_data.index
    per_euro = exchange_rates(new_data).reindex(dates)
    deposits = {currency: old_data[series] for currency, series in config.DEPOSIT_RATES.items()}
    prices = {}
    for series, source in sources.items():
        own = (new_data if source.data == "new" else old_data)[source.column].reindex(dates)
        if returns == "euro":
            if source.euro_column:
                prices[series] = new_data[source.euro_column].reindex(dates)
            else:
                prices[series] = own / per_euro[source.currency]
        elif returns == "hedged_free":
            prices[series] = own
        elif source.currency in deposits:
            prices[series] = own * deposits["EUR"] / deposits[source.currency]
    prices = pd.DataFrame(prices)
    prices[config.RISK_FREE_SERIES] = old_data[config.RISK_FREE_SERIES]
    benchmark = new_data[config.BENCHMARK_REQUEST[returns]].reindex(dates).rename("benchmark")
    if returns == "hedged":
        benchmark = (benchmark * deposits["EUR"] / deposits["USD"]).rename("benchmark")
    train = prices.loc[f"{config.TRAIN_YEARS[0]}-01-01":f"{config.TRAIN_YEARS[1]}-12-31"]
    test = prices.loc[f"{config.TEST_YEARS[0]}-01-01":f"{config.TEST_YEARS[1]}-12-31"]
    return train, test, benchmark


# ------------------------------------------------- the old data it starts from

def build_old_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rebuild the old data (local-currency train and test price levels) from the original raw exports.

    Joins every export, keeps only series with data on every day of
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
    All raw exports side by side, on the union of their dates.

    Datastream writes a column headed '#ERROR' for every series the licence
    could not download ('$$ER: E100, ACCESS DENIED'); those are dropped, as
    is 'Name.1', a second copy of the dates in the later export.
    """
    exports = pd.concat([read_export(path) for path in config.DATASTREAM_EXPORTS], axis=1)
    exports = exports.loc[:, ~exports.columns.str.startswith("#ERROR")]
    later = read_export(config.LATER_EXPORT).drop(columns="Name.1")
    return pd.concat([exports, later], axis=1).sort_index()


def read_export(path: str) -> pd.DataFrame:
    """One raw export: dates in the first column (headed 'Name' or 'Date'), one column per series."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index.name = "Date"
    return prices


def series_without_full_history(prices: pd.DataFrame) -> list[str]:
    """Series with a missing value anywhere between the first train day and the last test day."""
    period = prices.loc[f"{config.TRAIN_YEARS[0]}-01-01":f"{config.TEST_YEARS[1]}-12-31"]
    return list(period.columns[period.isna().any()])
