# backtest-sanity

Three honest checks for a trading backtest, in plain pandas:

1. **Costs.** Net every trade for exchange fees, slippage and perpetual funding, and see how much of the edge they eat.
2. **Out of sample.** Compare the trades before and after a hold-out date you chose *before* looking at results.
3. **Lookahead.** Catch a signal that uses data it could not have had at the time.

| Check | On the example data |
|---|---|
| Costs (5 bps fee + 2 bps slippage per side, plus funding) | +0.170% → +0.022% per trade, win rate 61.7% → 50.8%, 87% of the edge eaten |
| Hold-out from 2025-06-01 | +0.064% per trade in sample → −0.196% out of sample |
| Lookahead | whole-sample z-score flagged; 20-bar rolling mean passes |

Most strategies that look good in a backtest fail on one of these three. The checks take a minute and need nothing
but a CSV of trades (or your signal function).

## Install

```
pip install backtest-sanity
```

Or the latest code from GitHub: `pip install git+https://github.com/kauriq/backtest-sanity`.
Python 3.10 or newer. Dependencies: pandas and numpy.

## Quick start

The repository ships a made-up example (`examples/trades.csv`, fake symbols) of a strategy that looks fine at first:

```
$ backtest-sanity costs examples/trades.csv --fee-bps 0
Average gross return per trade: +0.170%   win rate 61.7%
```

Add a realistic 5 bps fee and 2 bps slippage per side, plus funding:

```
$ backtest-sanity costs examples/trades.csv --fee-bps 5 --slippage-bps 2 --funding examples/funding.csv
Trades: 240
Average gross return per trade: +0.170%   win rate 61.7%
Fees and slippage per trade:     -0.140%
Funding per trade:               -0.008%
Average net return per trade:    +0.022%   win rate 50.8%
Share of the gross edge eaten by costs: 87%
Break-even fee per side: 6.08 bps (with your slippage and funding)
```

Then hold out everything from June:

```
$ backtest-sanity split examples/trades.csv --fee-bps 5 --slippage-bps 2 --funding examples/funding.csv --holdout-from 2025-06-01
Hold-out from 2025-06-01 (net of costs)
In sample      trades   201   mean +0.064%   win rate 53.7%   t 1.58
Out of sample  trades    39   mean -0.196%   win rate 35.9%   t -2.27
- The edge disappears out of sample: positive before the hold-out date, zero or negative after it.
```

Add `--json` to either command for machine-readable output.

## From a Freqtrade backtest

Point either command at Freqtrade's results directory (it reads the run named in `.last_result.json`), at a
`backtest-result-*.zip`, or at the `.json` inside it:

```
backtest-sanity costs --from-freqtrade user_data/backtest_results --slippage-bps 2
backtest-sanity split --from-freqtrade user_data/backtest_results --slippage-bps 2 --holdout-from 2025-06-01
```

- Only closed trades are used; trades still open at the end of the backtest are left out and counted.
- The fee defaults to the one the backtest assumed (`fee_open`, `fee_close`). Pass `--fee-bps` to try your real
  fee tier instead.
- Funding comes from each trade's `funding_fees` (futures), unless you pass a `--funding` CSV.
- Several strategies in one result: choose one with `--strategy NAME`.

Freqtrade has its own `lookahead-analysis` and `recursive-analysis` commands; use those to test Freqtrade
strategies for lookahead. What this adds on top of a Freqtrade run is the cost and hold-out view: the break-even fee,
the share of the edge eaten by costs, and the edge before and after a date you chose in advance.

## From a vectorbt backtest

Export the trades, then point either command at the file (column names as in vectorbt 1.2.2):

```python
pf.trades.records_readable.to_csv("trades.csv", index=False)
```

```
backtest-sanity costs --from-vectorbt trades.csv --fee-bps 5
backtest-sanity split --from-vectorbt trades.csv --fee-bps 5 --holdout-from 2025-06-01
```

- Only fully closed positions are used. One still open is left out and counted, with its earlier partial exits.
- Partial exits of one position are combined into one trade, weighted by size.
- `--fee-bps` is required: the fees in the export are not read.
- The average prices include any slippage the backtest applied. Add `--slippage-bps` only for slippage it did not.
- `Column` becomes `symbol`. An export with several columns is refused unless you pass `--pool-columns`. Pool
  separate assets, not parameter combinations: export one combination at a time.
- A funding CSV with a `symbol` column must use the same names as `Column`; a trade without rates is an error.
- The funding CSV is checked: a `symbol` column when several assets are pooled, dates rather than numbers, no blank
  or repeated rows, and rates covering every trade.
- The output lists pooled columns, and `split` warns about positions with exits on both sides of the date.
- Read one export at a time: joined files repeat trade IDs and are refused.
- Each partial exit pays funding up to its own exit. Units added later are still charged from the first entry.
- vectorbt records the bar's label as the trade time. If your bars are labelled by their opening time and filled at
  the close, funding and the hold-out date are applied one bar early.

## Input

A CSV (or DataFrame) with one row per closed trade:

| column | meaning |
|---|---|
| `entry_time`, `exit_time` | timestamps, read as UTC |
| `side` | `long` / `short` (also `buy` / `sell`, `1` / `-1`) |
| `entry_price`, `exit_price` | average fill prices |
| `symbol` | optional; used to match funding rates per symbol |
| `funding_paid` | optional; funding already known per trade, as a fraction of notional (positive = paid) |

Returns are per unit of notional, before leverage. Fees and slippage are basis points **per side**, charged on entry
and on exit. Funding is optional: a CSV with `time`, `rate` (0.0001 = 0.01 % per funding event) and optionally
`symbol`. Longs pay a positive rate, shorts receive it; events strictly after entry and up to exit are counted. A
funding CSV, when given, replaces the `funding_paid` column.

## Lookahead check (Python)

```python
import pandas as pd
from backtest_sanity import check_lookahead

bars = pd.read_csv("bars.csv", index_col="time", parse_dates=True)

def my_signal(d):
    return (d["close"] > d["close"].rolling(20).mean()).astype(int)       # causal: passes

def leaky_signal(d):
    return (d["close"] - d["close"].mean()) / d["close"].std()            # whole-sample z-score: fails

print(check_lookahead(my_signal, bars).summary())
print(check_lookahead(leaky_signal, bars).summary())
```

The check computes the signal on the full history, then again on the history cut at evenly spaced bars. A causal
signal gives the same value at a bar both times. A value that changes once later bars exist means the signal used the
future: a centred rolling window, a negative `shift`, a normalisation over the whole sample, and so on.

## What it does not do

- It does not find strategies, give signals or say what to trade.
- A clean result is necessary, not sufficient. Passing all three checks does not mean a strategy will make money.
- The lookahead check only sees a leak when future data changes the signal's value at a checked bar. A leak that never
  changes a value there (for example a threshold far from the data) is not detected.
- The out-of-sample split is only honest if you picked the hold-out date before you looked at the results.

## Further reading

- [Why your crypto backtest lies: fees, funding and the hold-out you never opened](https://ninhle.com/en/why-your-crypto-backtest-lies/): the three checks, step by step, on the example data.
- [Backtest honestly: 12 checks before you risk money](https://github.com/kauriq/backtest-sanity/blob/main/docs/backtest-honestly-checklist.pdf): a one-page checklist (PDF) for the checks no tool can run for you.

## Development

```
pip install -e .[test]
pytest
```

Contributions are welcome: see [CONTRIBUTING.md](https://github.com/kauriq/backtest-sanity/blob/main/CONTRIBUTING.md).

## About

Built by [Ninhle](https://ninhle.com). The same checks are part of the research workflow in
[Kauriq](https://ninhle.com/en/kauriq/), self-hosted software for backtesting, forward testing and paper trading
your own crypto futures rules ([available on Whop](https://whop.com/kauriq/kauriq-trading-toolkit/), one payment, no subscription). This repository is independent and free to use under the MIT licence.

Trading leveraged futures can lose all your money quickly. Backtests do not predict results. This is software, not
financial advice.
