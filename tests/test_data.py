import numpy as np
import pandas as pd

from thesis import config
from thesis.data import daily_returns, load_sp500


def test_sp500_keeps_complete_stocks_and_fills_holidays(tmp_path, monkeypatch):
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
