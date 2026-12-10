import os

import numpy as np
import pandas as pd
import pytest

from thesis import config
from thesis.build_data import (
    build_old_data, build_train_test, exchange_rates, identify_sources, matching_currency, read_new_data,
)

needs_raw_data = pytest.mark.skipif(
    not all(os.path.exists(p) for p in [*config.DATASTREAM_EXPORTS, config.LATER_EXPORT,
                                        config.OLD_TRAIN_PATH, config.OLD_TEST_PATH]),
    reason="raw data files are not in the repository",
)
needs_new_data = pytest.mark.skipif(
    not all(os.path.exists(p) for p in [config.NEW_DATA_PATH, config.NEW_DATA_REQUESTS, config.OLD_TRAIN_PATH,
                                        config.TRAIN_PATH, config.BENCHMARK_PATH]),
    reason="data files are not in the repository",
)


def read(path):
    return pd.read_csv(path, index_col="Date", parse_dates=True)


@needs_new_data
def test_train_test_and_benchmark_are_rebuilt_from_the_old_and_new_data():
    old_data = pd.concat([read(config.OLD_TRAIN_PATH), read(config.OLD_TEST_PATH)])
    new_data = read_new_data()
    sources = identify_sources(new_data, old_data)
    train, test, benchmark = build_train_test(new_data, old_data, sources, config.RETURNS)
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
    new_data = pd.DataFrame({code: [2.0] for code in config.EXCHANGE_RATES.values()})
    rates = exchange_rates(new_data)
    assert list(rates.columns) == [*config.EXCHANGE_RATES, "EUR"] and rates["EUR"].iloc[0] == 1.0


@needs_raw_data
def test_old_data_is_rebuilt_exactly_from_raw_files():
    train, test = build_old_data()
    pd.testing.assert_frame_equal(train, read(config.OLD_TRAIN_PATH), check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(test, read(config.OLD_TEST_PATH), check_exact=True, check_freq=False)
