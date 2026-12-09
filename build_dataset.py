"""
Step 0: write the euro total-return data the analysis uses.

    dataset/series_sources.csv    source and currency of every series
    dataset/train.csv, test.csv   euro total-return levels
    dataset/benchmark.csv         Vanguard Total Bond Market ETF, euro total return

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
    print(f"{len(sources)} series; source currencies:")
    print(sources["currency"].value_counts().to_string())

    train, test, benchmark = build_train_test(download, local)
    train.to_csv(config.TRAIN_PATH)
    test.to_csv(config.TEST_PATH)
    benchmark.to_csv(config.BENCHMARK_PATH)


if __name__ == "__main__":
    main()
