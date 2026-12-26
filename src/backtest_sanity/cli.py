"""Command line: backtest-sanity costs | split, on a CSV of trades or an engine export."""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from . import __version__
from .costs import cost_report, net_returns
from .freqtrade import load_freqtrade
from .split import in_vs_out

RISK = "Backtests and paper runs do not predict results. This tool checks a backtest; it is not trading advice."


def _pct(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x * 100 + 0.0:+.3f}%"                      # + 0.0 turns -0.0 into 0.0


def _t(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _read_backtesting_py(path: str) -> pd.DataFrame:
    """Map the closed-trade CSV from backtesting.py to the input columns."""
    trades = pd.read_csv(path, dtype={"EntryTime": str, "ExitTime": str})
    columns = {"EntryTime": "entry_time", "ExitTime": "exit_time",
               "EntryPrice": "entry_price", "ExitPrice": "exit_price"}
    missing = [name for name in ("Size", *columns) if name not in trades]
    if missing:
        raise ValueError(f"backtesting.py CSV is missing: {', '.join(missing)}")
    if trades.empty:
        raise ValueError("backtesting.py CSV has no closed trades")
    size = pd.to_numeric(trades["Size"], errors="coerce")
    if not np.isfinite(size).all() or (size == 0).any():
        raise ValueError("backtesting.py Size must be finite and nonzero")

    result = trades[list(columns)].rename(columns=columns)
    for column in ("entry_time", "exit_time"):
        # Integer bars from a RangeIndex are not timestamps.
        if result[column].isna().any() or result[column].str.fullmatch(r"[+-]?\d+").any():
            raise ValueError("backtesting.py CSV needs timestamps from a date/time index")
    for column in ("entry_price", "exit_price"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if not np.isfinite(result[column]).all():
            raise ValueError("backtesting.py entry and exit prices must be finite")
    result["side"] = np.where(size > 0, "long", "short")
    return result


def main(argv: Optional[List[str]] = None, out: Callable[[str], None] = print) -> int:
    """Run one check and print it (or JSON with --json); returns 0, or 2 on bad input."""
    ap = argparse.ArgumentParser(prog="backtest-sanity", description="Honest checks for a trading backtest.")
    ap.add_argument("--version", action="version", version=f"backtest-sanity {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("costs", "net your trades for fees, slippage and funding"),
                           ("split", "compare results before and after a hold-out date")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("trades", nargs="?", help="CSV with entry_time, exit_time, side, entry_price, exit_price")
        p.add_argument("--from-freqtrade", metavar="PATH",
                       help="read a Freqtrade backtest result instead: its results directory, a "
                            "backtest-result-*.zip or the .json inside it")
        p.add_argument("--from-backtesting-py", metavar="PATH",
                       help="read the closed-trade CSV from backtesting.py")
        p.add_argument("--strategy", help="with --from-freqtrade: the strategy to read when the result holds several")
        p.add_argument("--fee-bps", type=float, help="exchange fee per side, in basis points (with --from-freqtrade: "
                                                     "defaults to the fee the backtest assumed)")
        p.add_argument("--slippage-bps", type=float, default=0.0, help="slippage per side, in basis points")
        p.add_argument("--funding", help="optional CSV with time, rate (and symbol) for perpetual funding; with "
                                         "--from-freqtrade the trades' own funding_fees are used unless you give one")
        p.add_argument("--json", action="store_true", help="print JSON instead of text")
        if name == "split":
            p.add_argument("--holdout-from", required=True, help="first day of the out-of-sample period, YYYY-MM-DD")
    a = ap.parse_args(argv)
    source: dict = {}
    try:
        if sum(value is not None for value in (a.trades, a.from_freqtrade, a.from_backtesting_py)) != 1:
            raise ValueError("give exactly one source: a trades CSV, --from-freqtrade PATH, or --from-backtesting-py PATH")
        if a.from_freqtrade:
            ft = load_freqtrade(a.from_freqtrade, a.strategy)
            trades, fee_bps = ft.trades, a.fee_bps
            if fee_bps is None:
                if ft.fee_bps is None:
                    raise ValueError("the Freqtrade result has no fee_open/fee_close: give --fee-bps")
                fee_bps = ft.fee_bps
            source = {"source": ft.source, "strategy": ft.strategy, "fee_bps_used": fee_bps,
                      "fee_from": "backtest" if a.fee_bps is None else "--fee-bps",
                      "skipped_open_trades": ft.skipped_open,
                      "funding_from": "--funding CSV" if a.funding else "freqtrade funding_fees"}
        else:
            if a.strategy:
                raise ValueError("--strategy only applies with --from-freqtrade")
            if a.fee_bps is None:
                raise ValueError("--fee-bps is required with a trades CSV")
            trades = _read_backtesting_py(a.from_backtesting_py) if a.from_backtesting_py else pd.read_csv(a.trades)
            fee_bps = a.fee_bps
        funding = pd.read_csv(a.funding) if a.funding else None
        net = net_returns(trades, fee_bps, a.slippage_bps, funding)
    except (OSError, ValueError, KeyError) as e:
        out(f"error: {e}")
        return 2
    if source and not a.json:
        out(f"Freqtrade result {source['source']}, strategy {source['strategy']}: {len(net)} closed trades"
            + (f" ({source['skipped_open_trades']} still open, left out)" if source["skipped_open_trades"] else ""))
        out(f"Fee per side: {source['fee_bps_used']:.2f} bps ({'from the backtest' if a.fee_bps is None else 'yours'})"
            f"; funding from {source['funding_from']}")
    if a.cmd == "costs":
        r = cost_report(net, a.slippage_bps)
        if a.json:
            out(json.dumps(dict(r.as_dict(), **source), indent=2))
            return 0
        share = "n/a (no positive gross edge)" if r.cost_share is None else f"{r.cost_share:.0%}"
        out(f"Trades: {r.trades}")
        out(f"Average gross return per trade: {_pct(r.gross_mean)}   win rate {r.gross_win_rate:.1%}")
        out(f"Fees and slippage per trade:     {_pct(-r.fees_mean)}")
        out(f"Funding per trade:               {_pct(-r.funding_mean)}")
        out(f"Average net return per trade:    {_pct(r.net_mean)}   win rate {r.net_win_rate:.1%}")
        out(f"Share of the gross edge eaten by costs: {share}")
        out(f"Break-even fee per side: {r.breakeven_fee_bps:.2f} bps (with your slippage and funding)")
    else:
        try:
            s = in_vs_out(net, a.holdout_from)
        except ValueError as e:
            out(f"error: {e}")
            return 2
        if a.json:
            out(json.dumps(dict(s.as_dict(), **source), indent=2, default=str))
            return 0
        out(f"Hold-out from {s.holdout_from} (net of costs)")
        for label, p in (("In sample", s.in_sample), ("Out of sample", s.out_of_sample)):
            out(f"{label:14} trades {p.trades:5}   mean {_pct(p.mean)}   win rate "
                f"{'n/a' if p.trades == 0 else f'{p.win_rate:.1%}'}   t {_t(p.t_stat)}")
        for f in s.findings:
            out(f"- {f}")
    out(RISK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
