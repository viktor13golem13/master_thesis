import os

import numpy as np
import pandas as pd
import pytest

from thesis import config
from thesis.data import (
    build_local_train_test, build_train_test, daily_returns, exchange_rates, matching_currency,
    read_library_download,
)

needs_raw_data = pytest.mark.skipif(
    not all(os.path.exists(p) for p in [*config.DATASTREAM_EXPORTS, config.LATER_EXPORT,
                                        config.TRAIN_LOCAL_PATH, config.TEST_LOCAL_PATH]),
    reason="raw data files are not in the repository",
)
needs_library_download = pytest.mark.skipif(
    not all(os.path.exists(p) for p in [config.LIBRARY_DOWNLOAD, config.LIBRARY_REQUESTS, config.TRAIN_LOCAL_PATH,
                                        config.SERIES_SOURCES_PATH, config.TRAIN_PATH, config.BENCHMARK_PATH]),
    reason="data files are not in the repository",
)


def read(path):
    return pd.read_csv(path, index_col="Date", parse_dates=True)


@needs_raw_data
def test_local_train_and_test_are_rebuilt_exactly_from_raw_files():
    train, test = build_local_train_test()
    pd.testing.assert_frame_equal(train, read(config.TRAIN_LOCAL_PATH), check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(test, read(config.TEST_LOCAL_PATH), check_exact=True, check_freq=False)


@needs_library_download
def test_train_test_and_benchmark_are_rebuilt_from_the_downloads():
    local = pd.concat([read(config.TRAIN_LOCAL_PATH), read(config.TEST_LOCAL_PATH)])
    train, test, benchmark = build_train_test(read_library_download(), local, config.RETURNS)
    pd.testing.assert_frame_equal(train, read(config.TRAIN_PATH), check_freq=False, rtol=1e-12)
    pd.testing.assert_frame_equal(test, read(config.TEST_PATH), check_freq=False, rtol=1e-12)
    pd.testing.assert_series_equal(benchmark, read(config.BENCHMARK_PATH).iloc[:, 0], check_freq=False, rtol=1e-12)
    assert train.notna().all().all() and test.notna().all().all() and benchmark.notna().all()


def test_matching_currency_finds_the_currency_that_gives_the_euro_version():
    days = pd.bdate_range("2020-01-01", periods=50)
    rng = np.random.default_rng(0)
    per_euro = pd.DataFrame({"USD": 1.1 + rng.normal(0, 0.01, 50), "JPY": 130 + rng.normal(0, 1, 50)}, index=days)
    per_euro["EUR"] = 1.0
    in_yen = pd.Series(100 + np.arange(50.0), index=days)
    euro = (in_yen / per_euro["JPY"]).round(4)              # rounded, as Datastream does
    euro.iloc[:10] = np.nan                                   # the euro version may start later
    currency, fit = matching_currency(in_yen, euro, per_euro)
    assert currency == "JPY" and fit < 1e-3
    currency, fit = matching_currency(2.5 * in_yen, euro, per_euro)    # source on a different base
    assert currency == "JPY" and fit < 1e-3


def test_exchange_rates_are_per_euro_with_euro_itself_one():
    download = pd.DataFrame({code: [2.0] for code in config.EXCHANGE_RATES.values()})
    rates = exchange_rates(download)
    assert list(rates.columns) == [*config.EXCHANGE_RATES, "EUR"] and rates["EUR"].iloc[0] == 1.0


def test_sp500_keeps_complete_stocks_and_fills_holidays(tmp_path, monkeypatch):
    from thesis.data import load_sp500
    days = pd.bdate_range("2000-01-03", "2001-12-31").delete(10)             # day 10 is a holiday
    prices = pd.DataFrame({"A": 1.0 + np.arange(len(days)) / 100, "B": np.nan,
                           config.SP500_INDEX: 100.0, config.SP500_TBILL: 5.0}, index=days)
    prices.loc[days[300]:, "B"] = 2.0                                         # listed later: removed
    prices.index.name = "Date"
    prices.to_csv(tmp_path / "prices.csv")
    monkeypatch.setattr(config, "SP500_PRICES_PATH", str(tmp_path / "prices.csv"))
    monkeypatch.setattr(config, "SP500_YEARS", (2000, 2001))

    dataset = load_sp500(verbose=False)
    assert list(dataset.train.columns) == ["A"] and list(dataset.report["series"]) == ["B"]
    assert len(dataset.train) == len(pd.bdate_range("2000-01-01", "2001-12-31"))
    holiday = pd.bdate_range("2000-01-03", "2001-12-31")[10]
    assert dataset.train.loc[holiday, "A"] == dataset.train["A"].iloc[9]     # previous price repeated
    assert np.allclose(daily_returns(dataset.risk_free).iloc[1:], 0.05 / 261)
