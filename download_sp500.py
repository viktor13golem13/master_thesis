"""
Download the S&P 500 data for main_sp500.py from free sources:
today's index members (Wikipedia) and, from Yahoo Finance (yfinance), their
daily prices, the index and the 13-week T-bill yield, 1989-2017. Prices are
adjusted for splits and dividends, so their returns are total returns.

The files go to dataset/sp500/ and, like the bond data, stay out of git.

    .venv/bin/python download_sp500.py
"""
import io
import os
import urllib.request

import pandas as pd
import yfinance as yf

from thesis import config

MEMBERS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def main():
    os.makedirs(os.path.dirname(config.SP500_PRICES_PATH), exist_ok=True)
    request = urllib.request.Request(MEMBERS_URL, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    page = urllib.request.urlopen(request, timeout=60).read().decode()
    members = pd.read_html(io.StringIO(page))[0]            # first table: the current members
    members.to_csv(config.SP500_MEMBERS_PATH, index=False)

    tickers = members["Symbol"].str.replace(".", "-", regex=False).tolist()   # Yahoo writes BRK.B as BRK-B
    prices = yf.download(tickers + [config.SP500_INDEX, config.SP500_TBILL], start="1989-12-01",
                         end="2018-01-01", auto_adjust=True, progress=False)["Close"]
    prices.index.name = "Date"
    prices.to_csv(config.SP500_PRICES_PATH)
    print(f"{len(members)} members, {prices.notna().any().sum()} series with data, "
          f"written to {config.SP500_PRICES_PATH}")


if __name__ == "__main__":
    main()
