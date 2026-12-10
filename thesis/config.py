"""
Every setting of the experiment, in pipeline order.

Change a value here and rerun main.py; no other file needs to change.
"""
import os

from thesis.centrality import (
    betweenness, degree, exponential, exponential_subgraph, katz, katz_min,
    katz_subgraph, nbtw, nbtw_exponential, nbtw_exponential_subgraph, nbtw_subgraph,
)
from thesis.graph import GraphType
from thesis.metrics import sharpe_ratio_lo

# --------------------------------------------------------------------- files
# Which returns the analysis uses (all total returns, built by build_dataset.py):
#   "euro"        - in euro, unhedged: what a euro investor earns, currency moves included
#   "hedged_free" - each index in its own currency: a euro investor who hedges the
#                   currency for free (ignoring the cost of hedging)
#   "hedged"      - hedged into euro at a cost: own-currency return minus the
#                   currency's deposit rate plus the euro deposit rate; only series
#                   with one currency that has a deposit rate (DEPOSIT_RATES)
# Switch with the environment variable, e.g. THESIS_RETURNS=hedged .venv/bin/python main.py
RETURNS = os.environ.get("THESIS_RETURNS", "euro")
SUFFIX = {"euro": "", "hedged_free": "_hedged_free", "hedged": "_hedged"}[RETURNS]   # added to every data and result file

TRAIN_PATH = f"dataset/train{SUFFIX}.csv"
TEST_PATH = f"dataset/test{SUFFIX}.csv"
BENCHMARK_PATH = f"dataset/benchmark{SUFFIX}.csv"  # Vanguard Total Bond Market ETF, total return
SERIES_SOURCES_PATH = "dataset/series_sources.csv" # identify_sources: where each series comes from, its currency
CLEANING_REPORT_PATH = f"dataset/cleaning_report{SUFFIX}.csv"
TRAIN_RESULTS_PATH = f"results_train{SUFFIX}.parquet"
STRATEGY_RETURNS_PATH = f"strategy_returns_train{SUFFIX}.npy"   # daily returns of each distinct strategy portfolio

# S&P 500 stocks, the paper's own data, as a check of the replication (main_sp500.py)
SP500_PRICES_PATH = "dataset/sp500/prices.csv"     # written by download_sp500.py
SP500_MEMBERS_PATH = "dataset/sp500/members.csv"   # index members on the day of the download
SP500_INDEX = "^GSPC"                              # the S&P 500 index (prices, without dividends), the paper's benchmark
SP500_TBILL = "^IRX"                               # 13-week T-bill yield in percent, the risk-free rate
SP500_YEARS = (2000, 2017)       # the paper: 1990-2017, but only half of today's members existed in 1990
SP500_RESULTS_PATH = "results_sp500.parquet"
SP500_STRATEGY_RETURNS_PATH = "strategy_returns_sp500.npy"

# ------------------------------------------------ 0. building train and test
# Every series in euro and as total return, as a euro investor would earn it:
# the old data below (local currency), plus the new data: the Datastream
# download of 1 December 2026 (see build_data.build_train_test).
NEW_DATA_PATH = "dataset/raw_files/datastream_2026-12-01.xlsx"
NEW_DATA_REQUESTS = "dataset/download_list/5_datastream_requests_short.txt"   # the code behind every column
NEW_DATA_SHEET_TYPOS = {'A_total_return_euro_"': "A_total_return_euro_3"}
CODE_MAP = "dataset/download_list/4_code_map.csv"                            # series name -> Datastream code
BENCHMARK_REQUEST = {"euro": "@BND(RI)~E", "hedged_free": "@BND(RI)", "hedged": "@BND(RI)"}   # BND in euro / in dollars

# Exchange rates in the new data: units of each currency per euro (WM/Reuters).
EXCHANGE_RATES = {
    "USD": "USEURSP", "GBP": "UKEURSP", "JPY": "JPEURSP", "CAD": "CNEURSP", "CNY": "CHEURSP",
    "CHF": "SWEURSP", "SEK": "SDEURSP", "NOK": "NWEURSP", "DKK": "DKEURSP", "AUD": "AUEURSP",
    "NZD": "NZEURSP", "SGD": "SGEURSP", "HKD": "HKEURSP", "KRW": "KOEURSP", "MYR": "MYEURSP",
    "IDR": "IDEURSP", "THB": "THEURSP", "PHP": "PHEURSP", "TWD": "TAEURSP", "INR": "INEURSP",
    "MXN": "MXEURSP", "ZAR": "SAEURSP", "PLN": "POEURSP", "CZK": "CZEURSP", "HUF": "HNEURSP",
    "ILS": "ISEURSP", "TRY": "TKEURSP", "BRL": "BREURSP",
}

# Deposit rates (total-return indices in the old data) for hedging into euro at a
# cost; 3-month where it exists, else the nearest maturity. The Hong Kong dollar is
# pegged to the US dollar and uses its rate.
DEPOSIT_RATES = {
    "EUR": "FTSE 3-Month Euro Eurodeposit - Total Return",
    "USD": "FTSE 3-Month US Dollar Eurodeposit - Total Return",
    "GBP": "FTSE 3-Month UK Sterling Eurodeposit - Total Return",
    "JPY": "FTSE 3-Month Japanese Yen Eurodeposit - Total Return",
    "CHF": "FTSE 3-Month Swiss Franc Eurodeposit - Total Return",
    "AUD": "FTSE 3-Month Australian Dollar Eurodeposit - Total Return",
    "CAD": "FTSE 3-Month Canadian Dollar Eurodeposit - Total Return",
    "ZAR": "FTSE 3-Month South African Rand Eurodeposit Index - Total Return",
    "SGD": "FTSE 3-Month Singapore Dollar Eurodeposit - Total Return",
    "MYR": "FTSE 2-Month Malaysian Ringgit Eurodeposit - Total Return",
    "PLN": "FTSE 2-Month Polish Zloty Eurodeposit - Total Return",
    "CZK": "FTSE 6-Month Czech Koruna Eurodeposit - Total Return",
    "DKK": "FTSE 6-Month Danish Krone Eurodeposit - Total Return",
    "HUF": "FTSE 6-Month Hungarian Forint Eurodeposit - Total Return",
    "HKD": "FTSE 3-Month US Dollar Eurodeposit - Total Return",
}
# A series whose old data matches no single currency this well is a
# multi-currency composite (see build_data.identify_sources).
MIXED_CURRENCY_FIT = 0.005

# Series of the local-currency universe left out of the euro data.
EXCLUDED_SERIES = {
    **dict.fromkeys([
        "FTSE Asian Broad Bond Index - Total Return",
        "FTSE Asian Government 10+Y Bond Index - Total Return",
        "FTSE Asian Government 15+Y Bond Index - Total Return",
        "FTSE Asian Government 7-10Y Bond Index - Total Return",
    ], "no access in the library's Datastream licence; currency unknown"),
    **dict.fromkeys([
        "FTSE Eurodollar Bond Index - Total Return",
        "FTSE Singapore Treasury Bond Index - Total Return",
        "FTSE World Broad Investment Grade 1-10Y Bond Index - Total Return",
        "FTSE World Broad Investment Grade 3-5Y Bond Index - Total Return",
        "FTSE World Government 7-10Y Bond Index - Total Return",
    ], "no Datastream code found; currency unknown"),
    **dict.fromkeys([
        "FTSE Act UK ILG over 10Y index - PRICE INDEX",
        "FTSE Asian Broad 1-3Y Bond Index - Total Return",
    ], "wrong Datastream code: another index was downloaded"),
    **dict.fromkeys([
        "FTSE Canada Treasury-Japanese Investment Trust Bond Index - Total Return",
        "FTSE Singapore Treasury-Japanese Investment Trust Bond Index - Total Return",
    ], "euro version only from 2022, and no single exchange rate links it to the old data"),
}

# The old data: local currency, as first downloaded (prices of 945 series; 282 of
# the 745 used were price indices without coupons).
OLD_TRAIN_PATH = "dataset/train_local.csv"
OLD_TEST_PATH = "dataset/test_local.csv"
# Datastream exports that share the same dates, in the order they are joined.
DATASTREAM_EXPORTS = [
    "dataset/raw_files/datase3.csv",
    "dataset/raw_files/dataset1.csv",
    "dataset/raw_files/dataset2.csv",
    "dataset/raw_files/dataset4.csv",
]
# A later, larger download with slightly different dates, joined by date.
LATER_EXPORT = "dataset/raw_files/new_bonds.csv"

TRAIN_YEARS = (2017, 2023)
TEST_YEARS = (2024, 2025)

# Removed by hand when the files were first built. They pass every other rule,
# but, like the BPAM BNM BOND index that was kept, they stopped moving in
# September 2016 (the stale-series rule in step 1 removes all three anyway).
REMOVED_BY_HAND = [
    "FTSE BPAM BNM MIXED IDX - TOT RETURN IND",
    "FTSE BPAM BNM SUKUK IDX - TOT RETURN IND",
]

# ------------------------------------------------------------------ 1. data
RISK_FREE_SERIES = "FTSE 3-Month Euro Eurodeposit - Total Return"   # already in euro

# Money-market series: not bonds, so never investable.
CASH_PATTERN = r"(?i)treasury bill|eurodeposit|monetary rate"

# A daily move larger than this is treated as a data glitch ...
GLITCH_THRESHOLD = 0.20
# ... except during genuine market events, here the September 2022 UK gilt
# (LDI) crisis, when long gilts really did move 20-35% in a day.
REAL_EVENT_WINDOWS = [("2022-09-23", "2022-10-14")]

# A series with more zero daily returns than this in any year is stale.
STALE_THRESHOLD = 0.20

# ----------------------------------------------------------- 2. correlation
WINDOW_LENGTH = 125                                  # trading days (paper, Sec. 3.1)
WINDOW_WEIGHTINGS = ("uniform", "paper", "recent")   # see correlation.window_weights
SHRINKAGE_OPTIONS = (False, True)                    # Ledoit-Wolf shrinkage (paper, Sec. 3.1)

# ----------------------------------------------------------------- 3. graph
# The matrix the graph is built from: the paper's correlations, covariances
# divided by the largest variance, or semicorrelations of joint losses
# ("downside") or joint gains ("upside", a control group); see
# correlation.correlation_for_year. Every graph but the correlation graph
# keeps as many edges as the correlation graph at the same θ
# (graph.matched_threshold), so in its rows θ stands for that density.
GRAPH_MATRICES = ("correlation", "covariance", "downside", "upside")
# Semicorrelations are never negative, so only the "positive" sign is tried,
# and they are not shrunk (see correlation.correlation_for_year).
SEMICORRELATION_MATRICES = ("downside", "upside")
THRESHOLDS = tuple(k / 10 for k in range(10))        # θ = 0.0, 0.1, ..., 0.9 (paper, Sec. 3.3)

# The paper's 4 transforms x 8 adjacency options give only 8 distinct graphs,
# because every threshold is >= 0 (see graph.GraphType); "damped" adds 4 more.
GRAPH_TYPES = [
    GraphType(sign, loops, weighted)
    for sign in ("positive", "absolute", "damped")
    for loops in (False, True)
    for weighted in (True, False)
]

# "damped" graphs only up to this θ: above it almost no negative correlation
# passes θ / c, so they equal the "positive" graphs.
DAMPED_MAX_THRESHOLD = 0.3

# ------------------------------------------------------------ 4. centrality
KATZ_FRACTIONS = tuple(k / 10 for k in range(1, 10))      # α = f / ρ(A)   (paper, Sec. 3.4)
NBTW_FRACTIONS = tuple(k / 10 for k in range(1, 10))      # α = f / ρ(A)  (the paper: f · μ)
EXPONENTIAL_BETAS = tuple(k / 10 for k in range(1, 11))   # β in e^{βA}, maximum 1

# Every (centrality function, parameter) pair tried on each graph.
# The order matters only for reproducibility: ties between bonds are broken
# with random numbers drawn in this order, so new measures go at the end.
# The NBTW exponential subgraph centrality is skipped on weighted graphs
# (see centrality.nbtw_exponential_subgraph).
CENTRALITIES = [
    (degree, None),
    *[(measure, f) for f in KATZ_FRACTIONS for measure in (katz, katz_subgraph)],
    (katz_min, None),
    *[(measure, b) for b in EXPONENTIAL_BETAS for measure in (exponential, exponential_subgraph)],
    *[(measure, f) for f in NBTW_FRACTIONS for measure in (nbtw, nbtw_subgraph)],
    (betweenness, None),
    *[(measure, b) for b in EXPONENTIAL_BETAS for measure in (nbtw_exponential, nbtw_exponential_subgraph)],
]

# ----------------------------------------------------------- 5. evaluation
PORTFOLIO_SIZES = (10, 15, 20, 25, 30, 40, 50, 75, 100)   # m, number of bonds held (the paper: 10)
SELECTIONS = ("central", "peripheral")

# ---------------------------------------------------------- 6. grid search
# Worker processes. Each can briefly need about 1 GB (the NBTW exponential's
# 3n x 3n matrix exponential); 16 workers ran a 15 GB laptop out of memory.
PROCESSES = 10

# Metric used to sort the results; any function from thesis.metrics.METRICS.
RANK_BY = sharpe_ratio_lo                # Lo (2002): Sharpe ratio corrected for autocorrelation

# -------------------------------------------------------- 7. MIQP baseline
MIQP_OBJECTIVES = ("min_variance", "min_variance_target_return")
MIQP_WEIGHTINGS = ("equal", "optimised")   # exactly m bonds at 1/m (MIQP), or free weights up to 1/m (QP)
MIQP_TIME_LIMIT = 300                  # seconds per problem; the best portfolio found is used
MIQP_RESULTS_PATH = f"results_miqp{SUFFIX}.parquet"

# ------------------------------------------------- 8. random-portfolio baseline
RANDOM_PORTFOLIOS = 10_000            # random portfolios per portfolio size m
RANDOM_SEED = 2026                    # fixed, so the draws are reproducible
RANDOM_RESULTS_PATH = f"results_random{SUFFIX}.parquet"

# ---------------------------------------------------------- 9. seed check
SEED_CHECK_TOP = 100                  # the best strategies by RANK_BY are rechecked ...
SEED_CHECK_SEEDS = 20                 # ... with this many other tie-breaking seeds
SEED_CHECK_RESULTS_PATH = f"results_seed_check{SUFFIX}.parquet"

# --------------------------------------------------- 11. parameter importance
IMPORTANCE_RESULTS_PATH = f"results_importance{SUFFIX}.csv"
