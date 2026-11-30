# Contributing

Thanks for helping. backtest-sanity checks a backtest; it does not find, rank or recommend strategies, and it gives no
trading signals. Contributions that keep it that way are welcome.

## Good places to start

- **Readers for other tools.** Like `--from-freqtrade`, a small reader that turns another engine's result file into
  the trade columns (`entry_time`, `exit_time`, `side`, `entry_price`, `exit_price`, optional `symbol` and
  `funding_paid`). backtesting.py, vectorbt and Jesse are obvious candidates.
- **A fourth check.** For example a correction for how many variants were tried (a deflated Sharpe ratio or a
  reality-check style test). Please open an issue first to agree on the method.
- **Clearer messages.** If an error or a finding confused you, that is a bug.

## How

1. Open an issue describing the change, unless it is a small fix.
2. `pip install -e .[test]` and `pytest` must pass. Add a test for every behaviour you add or change; a fix comes
   with a test that fails without it.
3. Keep dependencies to pandas and numpy.
4. Write messages and docs in plain English, with numbers rather than adjectives, and state limits plainly.

## What we will not merge

- Strategies, signals, or anything that says what to trade.
- Claims about profits, or examples built on real trading results.
- Telemetry or network calls.

By contributing you agree that your contribution is licensed under the MIT licence of this repository.
