"""Command line: backtest-sanity costs | split, on a CSV of trades."""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Callable, List, Optional

import pandas as pd

from . import __version__
from .costs import cost_report, net_returns
from .split import in_vs_out

RISK = "Backtests and paper runs do not predict results. This tool checks a backtest; it is not trading advice."


def _pct(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x * 100 + 0.0:+.3f}%"                      # + 0.0 turns -0.0 into 0.0


def _t(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def main(argv: Optional[List[str]] = None, out: Callable[[str], None] = print) -> int:
    """Run one check and print it (or JSON with --json); returns 0, or 2 on bad input."""
    ap = argparse.ArgumentParser(prog="backtest-sanity", description="Honest checks for a trading backtest.")
    ap.add_argument("--version", action="version", version=f"backtest-sanity {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("costs", "net your trades for fees, slippage and funding"),
                           ("split", "compare results before and after a hold-out date")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("trades", help="CSV with entry_time, exit_time, side, entry_price, exit_price")
        p.add_argument("--fee-bps", type=float, required=True, help="exchange fee per side, in basis points")
        p.add_argument("--slippage-bps", type=float, default=0.0, help="slippage per side, in basis points")
        p.add_argument("--funding", help="optional CSV with time, rate (and symbol) for perpetual funding")
        p.add_argument("--json", action="store_true", help="print JSON instead of text")
        if name == "split":
            p.add_argument("--holdout-from", required=True, help="first day of the out-of-sample period, YYYY-MM-DD")
    a = ap.parse_args(argv)
    try:
        trades = pd.read_csv(a.trades)
        funding = pd.read_csv(a.funding) if a.funding else None
        net = net_returns(trades, a.fee_bps, a.slippage_bps, funding)
    except (OSError, ValueError, KeyError) as e:
        out(f"error: {e}")
        return 2
    if a.cmd == "costs":
        r = cost_report(net, a.slippage_bps)
        if a.json:
            out(json.dumps(r.as_dict(), indent=2))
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
            out(json.dumps(s.as_dict(), indent=2, default=str))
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
