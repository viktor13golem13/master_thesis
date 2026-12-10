"""
Step 0: write the total-return data the analysis uses.

    dataset/series_sources.csv    source and currency of every series
    dataset/train.csv, test.csv   total-return levels in euro (unhedged)
    dataset/benchmark.csv         Vanguard Total Bond Market ETF, total return in euro
    dataset/*_hedged_free.csv     the same in each index's own currency (hedged for free)
    dataset/*_hedged.csv          the same hedged into euro at a cost (see config.RETURNS)

from the local-currency data (dataset/train_local.csv, test_local.csv) and
the Datastream download of 1 December 2026. Takes about a minute.
"""
import pandas as pd

from thesis import config
from thesis.data import build_train_test, identify_sources, read_library_download


def main():
    download = read_library_download()
    local = pd.concat([pd.read_csv(path, index_col="Date", parse_dates=True)
                       for path in (config.TRAIN_LOCAL_PATH, config.TEST_LOCAL_PATH)])

    sources = identify_sources(download, local)
    sources.to_csv(config.SERIES_SOURCES_PATH)
    print(f"{len(sources)} series; own currency:", sources["own_currency"].value_counts().to_dict())

    for returns, suffix in [("euro", ""), ("hedged_free", "_hedged_free"), ("hedged", "_hedged")]:
        train, test, benchmark = build_train_test(download, local, returns)
        train.to_csv(f"dataset/train{suffix}.csv")
        test.to_csv(f"dataset/test{suffix}.csv")
        benchmark.to_csv(f"dataset/benchmark{suffix}.csv")


if __name__ == "__main__":
    main()
