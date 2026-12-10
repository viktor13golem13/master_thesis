"""
Step 0: write the total-return data the analysis uses (see thesis.build_data).

    dataset/series_sources.csv    source and currency of every series
    dataset/train.csv, test.csv   total-return levels in euro (unhedged)
    dataset/benchmark.csv         Vanguard Total Bond Market ETF, total return in euro
    dataset/*_hedged_free.csv     the same in each index's own currency (hedged for free)
    dataset/*_hedged.csv          the same hedged into euro at a cost (see config.RETURNS)

from the old data (dataset/train_local.csv, test_local.csv, local currency)
and the new data (the Datastream download of 1 December 2026). Takes about a minute.

    .venv/bin/python build_dataset.py
"""
from thesis.build_data import build_dataset

if __name__ == "__main__":
    build_dataset()
