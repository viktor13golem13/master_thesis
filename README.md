# Graph centrality portfolios on bond indices

Master's thesis, KU Leuven (supervisors: Prof. Vannieuwenhoven and Prof. Noferini).

This code replicates Arslan, Noferini & Vrontos (2024), *Portfolio Management
Using Graph Centralities: Review and Comparison*, on 727 FTSE and iBoxx bond
indices (total return in euro) instead of S&P 500 stocks, and adds a held-out test set
(2024–2025), which the paper does not have.

## The idea

1. Measure how bond indices move together: one correlation matrix per year.
2. Turn the correlations into a graph: bonds are nodes, strongly correlated
   bonds are joined by an edge.
3. Score how *central* each bond is in that graph.
4. Invest next year in the *m* most central, or most peripheral, bonds.
5. Repeat for every combination of settings and see what works.

## Running it

```bash
python3 -m venv --without-pip .venv          # the system has no python3-venv
.venv/bin/python get-pip.py                  # from https://bootstrap.pypa.io/get-pip.py
.venv/bin/pip install -r requirements.txt

.venv/bin/python build_dataset.py            # total-return train/test/benchmark, all 3 versions (~1 min)
.venv/bin/python main.py                     # grid search on the training years (~4 h, 10 workers)
THESIS_RETURNS=hedged_free .venv/bin/python main.py   # the same, hedged for free (files get _hedged_free)
THESIS_RETURNS=hedged .venv/bin/python main.py        # the same, hedged at a cost (files get _hedged)
.venv/bin/python -m pytest                   # tests (~1 s)
```

`main.py` writes `results_train.parquet` (one row per strategy, with every
metric), `strategy_returns_train.npy` (daily returns of each of the ~264,000
distinct portfolios; the `series` column of a row points to its column) and
`dataset/cleaning_report.csv` (removed series and why).

## The code

The pipeline runs top to bottom in this order:

| Step | File | What it does | Paper |
|---|---|---|---|
| 0 | [thesis/build_data.py](thesis/build_data.py), [build_dataset.py](build_dataset.py) | Builds `train.csv` / `test.csv` / `benchmark.csv` (total return; euro, hedged for free, hedged at a cost) from the Datastream downloads | — |
| 1 | [thesis/data.py](thesis/data.py) | Loads prices, removes unusable series (duplicates, cash, broken or stale data) | — |
| 2 | [thesis/correlation.py](thesis/correlation.py) | One correlation matrix per year from all 125-day rolling windows in the year; optional Ledoit–Wolf shrinkage | 3.1 |
| 3 | [thesis/graph.py](thesis/graph.py) | Correlation (or covariance, semicorrelation) matrix → adjacency matrix (8 graph types, threshold θ) | 3.2–3.3 |
| 4 | [thesis/centrality.py](thesis/centrality.py) | Degree, Katz, Katz-min, exponential, their subgraph versions, NBTW (resolvent and exponential), betweenness; weights of the m most central or peripheral bonds | 2.1, 3.4 |
| 5 | [thesis/evaluate.py](thesis/evaluate.py) | Holds the chosen bonds for a year, produces daily portfolio returns | 2.2, 4 |
| | [thesis/metrics.py](thesis/metrics.py) | Sharpe, Sortino, drawdown, VaR, … — one function per metric | 2.3 |
| 6 | [thesis/grid_search.py](thesis/grid_search.py) | Runs steps 2–5 for every combination of settings | 4 |

Supporting files:

- [thesis/config.py](thesis/config.py) — **every setting of the experiment**: file paths, cleaning
  rules, thresholds, centrality parameters, portfolio sizes, and the metric
  that ranks strategies (`RANK_BY`).
- [thesis/parallel.py](thesis/parallel.py) — runs the grid search on all CPU cores.
- [thesis/simple_rules.py](thesis/simple_rules.py) — ranks bonds without a graph (average correlation,
  average covariance, volatility), evaluated alongside the grid: does the graph add anything?
- [thesis/plotting.py](thesis/plotting.py) — draws a graph, for figures.
- [thesis/random_baseline.py](thesis/random_baseline.py) and [random_baseline.py](random_baseline.py) — 10,000
  random portfolios per size m, walked forward like the graph strategies: what luck alone achieves.
- [thesis/seed_check.py](thesis/seed_check.py) and [seed_check.py](seed_check.py) — reruns the best
  strategies with random tie-breaking, to show how much luck that would bring in.
- [thesis/overfitting.py](thesis/overfitting.py) and [overfitting.py](overfitting.py) — is the best strategy
  just the luckiest of many? Deflated Sharpe Ratio (Bailey & López de Prado 2014), Probability of
  Backtest Overfitting (Bailey, Borwein, López de Prado & Zhu 2017) and the expected best of n
  random portfolios. The trials are the distinct peripheral graph strategies (the paper's hypothesis,
  fixed before seeing the bond data); all graph strategies are shown as a sensitivity check. Training
  years only.
- [thesis/miqp.py](thesis/miqp.py) and [miqp_baseline.py](miqp_baseline.py) — the MIQP baseline from the
  literature study: the m bonds with the lowest equal-weight variance, chosen by
  mixed-integer optimisation with Gurobi. Run `.venv/bin/python miqp_baseline.py`; it needs a
  Gurobi licence (students get a free named-user academic licence at gurobi.com,
  activated with `grbgetkey` from the university network or VPN).
- [download_sp500.py](download_sp500.py) and [main_sp500.py](main_sp500.py) — the paper's own kind of
  data, S&P 500 stocks, as a check of the replication (see below).
- [tests/](tests/) — checks the code against the paper (e.g. its toy example in
  Figure 2) and against brute-force computations.

Two conventions keep the pieces interchangeable:

- every centrality is `centrality(graph, parameter) -> scores`
- every metric is `metric(portfolio_returns, risk_free_returns) -> float`

## How train.csv and test.csv were built

Every series is a **total return in euro**: what a euro investor earns,
coupons included, without currency hedging. Two steps, each checked by a test.

**The old data** (`train_local.csv`, `test_local.csv`, in local currency):
`thesis.build_data.build_old_data()` recreates both files from `dataset/raw_files/`:

1. Join the four Datastream exports (`datase3`, `dataset1`, `dataset2`,
   `dataset4`), dropping the 11 `#ERROR` columns (series the licence could
   not download).
2. Add `new_bonds.csv` by date.
3. Keep only series with data on every day of 2017–2025 (this removes 31
   series that start later), minus two BPAM series removed by hand.
4. Split by year: 2017–2023 is train, 2024–2025 is test.

Constant and duplicate series were *not* removed at this stage; step 1
(`load_dataset`) removes them, together with other unusable series.

**The euro total return** (`build_dataset.py`): the old data had two problems:
prices in many currencies, and 282 of the 745 series were price indices without
coupons. The new data, a second Datastream download (1 December 2026,
`raw_files/datastream_2026-12-01.xlsx`) added euro versions, total-return
versions, 28 WM/Reuters exchange rates and the benchmark. Each series is then
*source / units of its currency per euro* (`thesis.build_data.build_train_test`):

| Series | Source | Currency |
|---|---|---|
| 270 total-return series with a euro version for all of 2017–2025 | Datastream's euro version (`~E`) | — |
| 181 total-return series whose euro version starts later | the old data | found from the euro version |
| 230 former price-only series | Datastream's total return in local currency (`(RI)`) | found from the euro version |
| 51 iBoxx ABF Pan-Asia indices (no euro version) | `(RI)` | USD, or THB for the two "THB Index" series |

Datastream's own euro version is not used for the price-only series: it is
rounded, and for currencies such as the rupiah its values are about 0.01, so
most daily moves are lost. **The currency** of a source is the one, among the
28, whose exchange rate turns it into the euro version on the days both exist
(`matching_currency`): for the right currency, log(source / rate) − log(euro version)
is constant (the two may start from a different base), for a wrong one it moves
with the exchange rate. `dataset/series_sources.csv` has, for every series,
where its own-currency total return is (`data`: old or new, `column`), its
Datastream euro version if that is used as is (`euro_column`), its `currency`
and the size of that leftover movement (`fit`, median 0, at most 0.018).

13 series are left out (`config.EXCLUDED_SERIES`): no access or no Datastream
code (9), a code that turned out to be another index (2), and two whose
euro version starts in 2022 and matches no single currency. Of the remaining
732, step 1 removes 5 duplicates and the cash series, leaving **727**.
The risk-free rate is the FTSE 3-Month Euro Eurodeposit (total return, in euro).
2026 is not used: the Eurodeposit series is only in the old data, which ends in 2025.

**Three versions of the returns** (`config.RETURNS`, set with `THESIS_RETURNS`).
In euro, returns include currency moves, which shape the graph: the dollar-linked
indices move together with the dollar and form its largest cluster. The hedged
versions remove the currency, which separates what the graph finds in bonds
from what it finds in currencies.

| Version | Every series is | Series | Benchmark |
|---|---|---|---|
| `euro` (default) | its total return in euro, unhedged | 727 | BND in euro |
| `hedged_free` | its total return in its own currency: hedged into euro for free | 727 | BND in dollars |
| `hedged` | hedged into euro at a cost: own-currency return − its deposit rate + euro deposit rate | 568 | BND, hedged the same way |

Hedging is not free: a forward contract costs the interest-rate difference
between the two currencies. `hedged_free` ignores this, so a short-dated
dollar bond earns the dollar rate against a euro risk-free rate, which
flatters bonds from high-rate countries. `hedged` charges it, using the
deposit-rate indices of the old data (`config.DEPOSIT_RATES`, 3-month
where available; the Hong Kong dollar, pegged to the dollar, uses the dollar
rate). It leaves out series without a deposit rate for their currency
(CNY, PHP, THB, KRW, IDR, INR, MXN, NOK, NZD, SEK) and 15 multi-currency
composites, whose old data matches no single currency (`currency` "mixed"
in `dataset/series_sources.csv`).

## The grid

| Setting | Values |
|---|---|
| Matrix | correlation (paper), covariance divided by the largest variance, downside and upside semicorrelation (unshrunk, positive sign only) |
| Window weighting | uniform, paper (older windows weigh more, as printed), recent |
| Shrinkage | no, yes |
| Graph type | sign (positive / absolute / damped) × loops × weighted = 12; damped only for θ ≤ 0.3 |
| Threshold θ | 0.0, 0.1, …, 0.9 |
| Centrality | 69 variants (measure × parameter), plus 10 NBTW exponential subgraph variants on unweighted graphs |
| Selection | central, peripheral |
| Portfolio size m | 10, 15, 20, 25, 30, 40, 50, 75, 100 |

In total 1,854,144 graph strategies, plus 234 from the simple rules,
evaluated walk-forward: the correlations of year *y* choose the bonds held
in year *y + 1*, with equal weights.

## Check on the paper's own data: S&P 500 stocks

`main_sp500.py` runs the paper's graph settings (correlation, printed window
weighting, with and without shrinkage, the 8 graph types, every θ) on S&P 500
stocks, walking forward from 2000 to 2017, with no held-out test set, as in the paper.
Download the data first:

```bash
.venv/bin/python download_sp500.py     # free sources: Wikipedia (members), Yahoo Finance (prices)
.venv/bin/python main_sp500.py         # ~12 min, 10 workers
```

- **Stocks**: today's index members (on the day of the download) with a price on every
  day of 2000–2017: 343 stocks. No other cleaning. Prices are adjusted for splits and
  dividends, so returns are total returns.
- **Survivorship bias**: firms that left the index are missing, which inflates returns
  (equal weight earns 16% a year in 2001–2017, the index 6% without dividends). The
  comparison of central and peripheral portfolios, drawn from the same stocks, is affected less.
- **2000–2017 instead of the paper's 1990–2017**: only 237 of today's members have data
  back to 1990, 343 back to 2000; later starts add fewer stocks per year.
- **Benchmark**: the S&P 500 index (a price index, without dividends); risk-free rate:
  the 13-week T-bill yield. Prices are put on every weekday (holidays repeat the previous
  price), as in the bond files, so a year has 261 days for both datasets.

## Differences from the paper

- **Bonds, not stocks**: the indices are converted to euro (unhedged), so
  currency moves are part of their returns, and they trade in different time
  zones, which lowers measured correlations for, e.g., Asian markets.
- **Held-out test set** (2024–2025), untouched while choosing strategies.
- **Graph types**: the paper's 4 transforms × 8 adjacency options reduce to
  8 distinct graphs, because every θ ≥ 0. The paper describes transform A3
  as "the positive part of the negative elements", but its A3 results
  (Tables 6–7) are identical to its |C| results (Tables 2–3), so A3 is
  treated as |C|. Read literally, A3 would connect only negatively
  correlated bonds; on bond data that graph is almost empty above θ = 0.2.
- **Damped graphs** (not in the paper): between "positive" (negative
  correlations ignored) and "absolute" (they count fully), a negative
  correlation x counts as 0.75·|x|, so it becomes an edge only if |x| > θ / 0.75.
  Only for θ ≤ 0.3: above that almost no bond pair is negative enough, and
  the graph equals the positive one.
- **Ties** between equally central bonds (e.g. isolated nodes) for the last
  places of a portfolio are not broken at all: those places are shared
  evenly by all tied bonds (`centrality.select_weights`), the average portfolio
  over every random tie-break. With random tie-breaking, the best training
  strategies turned out to be mostly lucky draws: rechecked with 20 other
  seeds, the median Sharpe ratio (SR_Lo) of the top 100 fell from 0.66 to
  −0.13 (`seed_check.py`). Even 2% isolated bonds is about 15 tied bonds,
  so "the m most peripheral bonds" is often a choice among tied bonds; such
  a portfolio then holds more than m bonds (column `bonds_held`).
- **Correlation windows**: every 125-day window that fits in the year
  (about 137) is averaged, not only the last 125.
- **Volatility**: daily bond-index returns are autocorrelated, so the
  daily SD understates risk. Besides the paper's daily SD and Sharpe ratio,
  every strategy also gets a Lo (2002) version (SD_Lo / SR_Lo: q = 261,
  autocorrelations beyond lag 20 taken as zero), a monthly-block and a
  yearly-block version (SD_M / SR_M, SD_Y / SR_Y). Strategies are ranked by
  SR_Lo; `choose_volatility.py` shows why (training years only).
- **Covariance graphs** in addition to correlation graphs. Weighted degree in
  a covariance graph is proportional to a bond's contribution to the variance
  of the equal-weight portfolio, which links the graph to minimum variance.
  The covariance matrix is divided by the largest variance (entries stay in
  [−1, 1]), but covariances are so much smaller than correlations that a
  fixed θ ≥ 0.1 leaves the graph almost empty. A covariance graph therefore
  keeps as many edges as the correlation graph at the same θ, the strongest
  ones, so both are compared at equal density.
- **Semicorrelation graphs** (supervisor's suggestion): correlation and
  covariance treat falling together and rising together the same. The
  downside semicorrelation counts only days on which both bonds are below
  their mean (Bollerslev, Li, Patton & Quaedvlieg 2020), so peripheral bonds
  in its graph are those that do not fall with the others; the upside
  version is the control group. Semicorrelations are never negative and
  about 0.3 even for unrelated bonds, so these graphs also keep as many
  edges as the correlation graph, and only the "positive" sign and no
  shrinkage are tried.
- **Simple rules without a graph** (lowest average correlation, lowest
  contribution to equal-weight variance, lowest volatility) as a baseline.
- **Window weighting** is a parameter, because the printed formula gives older
  windows more weight, the opposite of Pozzi et al. (2013).
- **Portfolio sizes**: 9 values of *m* from 10 (the paper's only value) to 100.
- **NBTW exponential centralities.** Unweighted graphs use the 2n × 2n
  formula of Arrigo, Grindrod, Higham & Noferini (2018, Thm 2.1). Weighted
  graphs use the edge-level formula of Arrigo, Higham, Noferini & Wood
  (2024, Thm 4.6): an m × m edge matrix, m up to ~550,000 directed edges
  here, which is never formed; only its products with vectors are needed
  (its Taylor series, summed directly until every score is provably within
  10⁻⁶ relative), up to ~5 s per graph. The weighted
  *subgraph* version needs one such computation per bond (a few minutes per
  sparse graph, several hundred hours for the grid), so it is implemented
  (`weighted_nbtw_exponential_subgraph`) but not part of the grid.
- **NBTW's α** is a fraction of 1/ρ(A), as for Katz, instead of a fraction of the NBTW
  convergence radius μ (which needs a numerical search); every such α is valid because μ > 1/ρ(A).
- **Benchmark**: the Vanguard Total Bond Market ETF (BND, total return in
  euro) instead of the S&P 500 index, plus the equal-weight portfolio of all
  bonds.
- **Only equal weights** so far; the paper's minimum-variance and
  mean-variance portfolios are optional future work.
