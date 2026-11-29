import os

import numpy as np
import pandas as pd
import pytest

from thesis import config
from thesis.data import build_train_test, daily_returns

needs_raw_data = pytest.mark.skipif(
    not all(os.path.exists(p) for p in [*config.DATASTREAM_EXPORTS, config.LATER_EXPORT,
                                        config.TRAIN_PATH, config.TEST_PATH]),
    reason="raw data files are not in the repository",
)


@needs_raw_data
def test_train_and_test_are_rebuilt_exactly_from_raw_files():
    train, test = build_train_test()
    expected_train = pd.read_csv(config.TRAIN_PATH, index_col="Date", parse_dates=True)
    expected_test = pd.read_csv(config.TEST_PATH, index_col="Date", parse_dates=True)
    pd.testing.assert_frame_equal(train, expected_train, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(test, expected_test, check_exact=True, check_freq=False)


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
