"""Net a list of trades for fees, slippage and perpetual funding, and show how much of the edge the costs eat.

Returns are per unit of notional, before leverage: a long from 100 to 101 is +0.01. Fees and slippage are given in
basis points per side and charged on entry and on exit. Funding, when given, is the rate of each funding event
(0.0001 = 0.01 %); a long pays a positive rate and a short receives it. Without a funding table, an optional
funding_paid column on the trades (fraction of notional, positive = paid) is used instead.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED = ("entry_time", "exit_time", "side", "entry_price", "exit_price")
_SIDES = {"long": 1, "buy": 1, "1": 1, "+1": 1, "1.0": 1, "short": -1, "sell": -1, "-1": -1, "-1.0": -1}


def load_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Checked copy of a trade list: UTC times, side as +1/-1, positive prices, exits not before entries."""
    missing = [c for c in REQUIRED if c not in trades.columns]
    if missing:
        raise ValueError(f"trades need the columns {', '.join(REQUIRED)}; missing: {', '.join(missing)}")
    t = trades.copy()
    for col in ("entry_time", "exit_time"):
        t[col] = pd.to_datetime(t[col], utc=True)
    side = t["side"].astype(str).str.strip().str.lower().map(_SIDES)
    if side.isna().any():
        raise ValueError("side must be long/short, buy/sell or 1/-1")
    t["side"] = side.astype(int)
    for col in ("entry_price", "exit_price"):
        t[col] = pd.to_numeric(t[col], errors="raise").astype(float)
        if (t[col] <= 0).any():
            raise ValueError(f"{col} must be positive")
    if (t["exit_time"] < t["entry_time"]).any():
        raise ValueError("a trade exits before it enters")
    return t.reset_index(drop=True)


def funding_cost(trades: pd.DataFrame, funding: pd.DataFrame) -> pd.Series:
    """Funding paid by each trade as a fraction of notional, summed over the events in (entry, exit].

    funding has the columns time and rate, and optionally symbol (then matched to the trades' symbol column).
    """
    if not {"time", "rate"} <= set(funding.columns):
        raise ValueError("funding needs the columns time and rate")
    f = funding.copy()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    f["rate"] = pd.to_numeric(f["rate"], errors="raise").astype(float)
    out = pd.Series(0.0, index=trades.index)
    by_symbol = "symbol" in f.columns and "symbol" in trades.columns
    groups = trades.groupby("symbol").groups if by_symbol else {None: trades.index}
    for sym, idx in groups.items():
        g = (f[f["symbol"] == sym] if by_symbol else f).sort_values("time")
        if g.empty:
            continue
        times = g["time"].to_numpy(dtype="datetime64[ns]")
        cum = np.concatenate([[0.0], np.cumsum(g["rate"].to_numpy())])
        part = trades.loc[idx]
        lo = np.searchsorted(times, part["entry_time"].to_numpy(dtype="datetime64[ns]"), side="right")
        hi = np.searchsorted(times, part["exit_time"].to_numpy(dtype="datetime64[ns]"), side="right")
        out.loc[idx] = part["side"].to_numpy() * (cum[hi] - cum[lo])
    return out


def net_returns(trades: pd.DataFrame, fee_bps: float, slippage_bps: float = 0.0,
                funding: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per-trade gross return, costs and net return (fractions of notional)."""
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError("fees and slippage cannot be negative")
    t = load_trades(trades)
    t["gross"] = t["side"] * (t["exit_price"] / t["entry_price"] - 1.0)
    t["fees"] = 2.0 * (fee_bps + slippage_bps) / 1e4
    if funding is not None:                              # a funding CSV wins over a funding_paid column
        t["funding"] = funding_cost(t, funding)
    elif "funding_paid" in t.columns:                    # per trade, fraction of notional, positive = paid
        t["funding"] = pd.to_numeric(t["funding_paid"], errors="raise").astype(float)
    else:
        t["funding"] = 0.0
    t["net"] = t["gross"] - t["fees"] - t["funding"]
    return t


@dataclass(frozen=True)
class CostReport:
    trades: int
    gross_mean: float
    net_mean: float
    fees_mean: float
    funding_mean: float
    gross_win_rate: float
    net_win_rate: float
    cost_share: Optional[float]          # share of the average gross return eaten by costs (None when gross <= 0)
    breakeven_fee_bps: float             # fee per side at which the average net return is zero

    def as_dict(self) -> dict:
        return asdict(self)


def cost_report(net: pd.DataFrame, slippage_bps: float = 0.0) -> CostReport:
    """Summary of a net_returns() table."""
    if net.empty:
        raise ValueError("no trades")
    g, n, fe, fu = (float(net[c].mean()) for c in ("gross", "net", "fees", "funding"))
    share = (fe + fu) / g if g > 0 else None
    breakeven = (g - fu) / 2.0 * 1e4 - slippage_bps
    return CostReport(trades=len(net), gross_mean=g, net_mean=n, fees_mean=fe, funding_mean=fu,
                      gross_win_rate=float((net["gross"] > 0).mean()), net_win_rate=float((net["net"] > 0).mean()),
                      cost_share=share, breakeven_fee_bps=breakeven)
