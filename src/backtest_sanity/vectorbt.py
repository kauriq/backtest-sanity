"""Read a vectorbt trade export as a backtest-sanity trade list.

Accepted input: a CSV of pf.trades.records_readable, written with .to_csv(). Column names are those of vectorbt 1.2.2.
vectorbt itself is not imported.

Only positions that are fully closed are used: one with an Open row is left out, earlier partial exits included. A trade still open at the end of the backtest has an exit time and price in
the export too (the last bar), so Status is what tells them apart. Column becomes symbol, unless every trade has the
value 0, which is what an unnamed single series gets. Times without a time zone are read as UTC.

vectorbt writes one row per exit. Closed rows of one position (same Column and Position Id) are combined into one trade:
prices weighted by Size, from the first entry to the last exit. Rows from several columns are refused unless
pool_columns is set, because they may be parameter combinations of one strategy rather than separate trades.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import numpy as np
import pandas as pd

from .costs import funding_cost, load_trades

COLUMNS = {"Entry Timestamp": "entry_time", "Exit Timestamp": "exit_time", "Direction": "side",
           "Avg Entry Price": "entry_price", "Avg Exit Price": "exit_price"}


@dataclass(frozen=True)
class VectorbtTrades:
    trades: pd.DataFrame            # entry_time, exit_time, side, entry_price, exit_price, and symbol if there is one
    source: str                     # the file read
    skipped_open: int               # positions still open at the end of the backtest, left out
    skipped_exits: int              # partial exits of those positions, left out with them
    exits: pd.DataFrame             # one row per exit used, with the position (row of trades) it belongs to
    pooled: Dict[str, int]          # trades per column when several were pooled, else empty


def _utc(value: object) -> pd.Timestamp:
    """One time at a time: pandas writes whole and fractional seconds differently in the same column."""
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def read_as_text(path: Union[str, Path], column: str) -> pd.Series:
    """One CSV column exactly as written: "001" stays "001" and "NA" is a name, not a missing value."""
    return pd.read_csv(path, usecols=[column], dtype=str, keep_default_na=False)[column]


def load_vectorbt(path: Union[str, Path], pool_columns: bool = False) -> VectorbtTrades:
    """Closed trades from a vectorbt records_readable CSV, in backtest-sanity's trade columns."""
    f = Path(path)
    raw = pd.read_csv(f)
    missing = [c for c in (*COLUMNS, "Column", "Status", "Size", "Position Id", "Exit Trade Id") if c not in raw.columns]
    if missing:
        raise ValueError(f"{f.name} is not a vectorbt trade export (records_readable); missing: {', '.join(missing)}")
    raw["Column"] = read_as_text(f, "Column")
    status = raw["Status"].astype(str).str.strip().str.lower()
    if not status.isin(["open", "closed"]).all():
        raise ValueError(f"{f.name}: Status must be Open or Closed")
    if raw["Position Id"].isna().any():
        raise ValueError(f"{f.name}: a trade has no Position Id")
    if raw["Exit Trade Id"].isna().any() or raw["Exit Trade Id"].duplicated().any():
        raise ValueError(f"{f.name}: Exit Trade Id is blank or repeated: are several exports joined? Read one at a time")
    column = raw["Column"].astype(str)
    position = pd.MultiIndex.from_arrays([column, raw["Position Id"]])
    still_open = position.isin(position[(status == "open").to_numpy()])
    closed = raw[~still_open]
    if closed.empty:
        raise ValueError(f"no closed trades in {f.name}")
    skipped_exits = int((still_open & (status == "closed").to_numpy()).sum())
    for col in ("Entry Timestamp", "Exit Timestamp"):
        if closed[col].isna().any():
            raise ValueError(f"{f.name}: a closed trade has no {col}")
        if pd.to_numeric(closed[col], errors="coerce").notna().any():      # value by value: open rows may be text
            raise ValueError(f"{col} holds numbers, not dates: run the backtest on data with a datetime index")
    trades = closed[list(COLUMNS)].rename(columns=COLUMNS)
    for col in ("entry_time", "exit_time"):
        trades[col] = pd.to_datetime(trades[col].map(_utc), utc=True)
    # every row is checked here: once a position's rows are combined, a bad one can no longer be seen
    if (trades["exit_time"] < trades["entry_time"]).any():
        raise ValueError(f"{f.name}: a trade exits before it enters")
    size = pd.to_numeric(closed["Size"], errors="raise").astype(float)
    if not (np.isfinite(size) & (size > 0)).all():
        raise ValueError(f"{f.name}: Size must be a positive, finite number")
    for col in ("entry_price", "exit_price"):
        price = pd.to_numeric(trades[col], errors="raise").astype(float)
        if not (np.isfinite(price) & (price > 0)).all():
            raise ValueError(f"{f.name}: {col} must be a positive, finite number")
        trades[col] = price * size
    trades["size"] = size
    column = column[closed.index]
    names = list(column.unique())
    if len(names) > 1 and not pool_columns:
        shown = ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")
        raise ValueError(f"{f.name} holds trades from {len(names)} columns ({shown}): export one column, or pool "
                         "them with --pool-columns (not for parameter combinations of one strategy)")
    trades["symbol"] = column
    sides = closed["Direction"].astype(str).str.strip().str.lower()
    if (sides.groupby([column, closed["Position Id"]]).nunique() > 1).any():
        raise ValueError(f"{f.name}: the rows of one position have different directions")
    number = trades.groupby([column, closed["Position Id"]], sort=False).ngroup()
    exits = trades.assign(position=number, entry_price=trades["entry_price"] / size,
                          exit_price=trades["exit_price"] / size).reset_index(drop=True)
    if (trades["entry_time"].groupby(number.to_numpy()).nunique() > 1).any():
        raise ValueError(f"{f.name}: the rows of one position have different entry times")
    trades = trades.groupby(number.to_numpy()).agg(
        {"entry_time": "min", "exit_time": "max", "side": "first", "entry_price": "sum", "exit_price": "sum",
         "size": "sum", "symbol": "first"}).reset_index(drop=True)
    for col in ("entry_price", "exit_price"):
        trades[col] = trades[col] / trades["size"]
    trades = trades.drop(columns="size")
    # one vectorbt column holds one position at a time, so an overlap means several columns share a name
    for name, g in trades.sort_values(["entry_time", "exit_time"]).groupby("symbol"):
        if (g["entry_time"] < g["exit_time"].cummax().shift()).any():
            raise ValueError(f"{f.name}: positions of column {name} overlap, so it holds more than one vectorbt column "
                             "(parameter combinations?): export one combination at a time")
    pooled = {str(k): int(n) for k, n in trades["symbol"].value_counts(sort=False).items()} if len(names) > 1 else {}
    if names == ["0"]:
        trades, exits = trades.drop(columns="symbol"), exits.drop(columns="symbol")
    open_positions = len(set(position[still_open]))
    return VectorbtTrades(trades=trades, source=str(f), skipped_open=open_positions, skipped_exits=skipped_exits,
                          exits=exits, pooled=pooled)


def funding_per_position(result: VectorbtTrades, funding: pd.DataFrame) -> pd.DataFrame:
    """result.trades with funding_paid: each exit pays from the entry to its own exit, weighted by entry notional."""
    funding = match_funding(result.exits, funding)
    exits = load_trades(result.exits)
    weight = exits["size"] * exits["entry_price"]
    paid = (funding_cost(exits, funding) * weight).groupby(exits["position"]).sum()
    return result.trades.assign(funding_paid=(paid / weight.groupby(exits["position"]).sum()).to_numpy())


def straddling(result: VectorbtTrades, holdout_from: str) -> int:
    """Positions with exits both before the hold-out date and from it on; `split` counts each by its last exit."""
    cut = pd.Timestamp(holdout_from)
    cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut.tz_convert("UTC")
    exits = result.exits.groupby("position")["exit_time"]
    return int(((exits.min() < cut) & (exits.max() >= cut)).sum())


def match_funding(trades: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """A checked copy of the funding table: nothing that would silently charge a trade too little or too much."""
    if not {"time", "rate"} <= set(funding.columns):
        raise ValueError("funding needs the columns time and rate")
    funding = funding.copy()
    several = "symbol" in trades.columns and trades["symbol"].nunique() > 1
    if "symbol" not in funding.columns:
        extra = [c for c in funding.columns if c not in ("time", "rate") and not str(c).startswith("Unnamed")]
        if several or extra:
            raise ValueError("the funding CSV needs a column named symbol" + (f" (it has: {', '.join(map(str, extra))})"
                                                                              if extra else " for several assets"))
    else:
        funding["symbol"] = funding["symbol"].astype(str)
    if funding["time"].isna().any() or pd.to_numeric(funding["time"], errors="coerce").notna().any():
        raise ValueError("funding times must be dates: none blank, no epoch numbers")
    funding["time"] = pd.to_datetime(funding["time"].map(_utc), utc=True)
    funding["rate"] = pd.to_numeric(funding["rate"], errors="raise").astype(float)
    if not np.isfinite(funding["rate"]).all():
        raise ValueError("funding rates must be finite numbers, none blank")
    keys = ["time", "symbol"] if "symbol" in funding.columns else ["time"]
    if funding.duplicated(keys).any():
        raise ValueError("the funding CSV has two rates for the same time" + (" and symbol" if len(keys) > 1 else ""))
    by_symbol = "symbol" in funding.columns and "symbol" in trades.columns
    if by_symbol:
        missing = sorted(set(trades["symbol"]) - set(funding["symbol"]))
        if missing:
            raise ValueError(f"the funding CSV has no rates for: {', '.join(missing)} (its symbols: "
                             f"{', '.join(sorted(set(funding['symbol'])))}); names must equal the export's Column")
    elif "symbol" in funding.columns and funding["symbol"].nunique() > 1:
        raise ValueError("the export has no symbol (Column is 0) but the funding CSV holds several: keep one")
    for name, group in (trades.groupby("symbol") if by_symbol else [(None, trades)]):
        _check_coverage(group, funding[funding["symbol"] == name] if by_symbol else funding, name)
    return funding


def _check_coverage(trades: pd.DataFrame, funding: pd.DataFrame, name: object) -> None:
    """Fail if a trade spans, or sits in, a stretch with no funding rates."""
    times = funding["time"].sort_values().reset_index(drop=True)
    # exchanges fund at least every 8 hours; a slower table is judged by its own usual step
    limit = pd.Timedelta(hours=8, minutes=1)
    if len(times) > 1:
        limit = max(limit, 1.5 * times.diff().median())
    for entry, exit_ in zip(trades["entry_time"], trades["exit_time"]):
        lo, hi = times.searchsorted(entry, side="right"), times.searchsorted(exit_, side="right")
        chain = [entry, *times.iloc[lo:hi], exit_]
        covered = all(b - a <= limit for a, b in zip(chain, chain[1:]))
        if hi == lo:                              # no event inside: there must be one close by
            covered = covered and ((lo > 0 and entry - times.iloc[lo - 1] <= limit)
                                   or (lo < len(times) and times.iloc[lo] - exit_ <= limit))
        if not covered:
            of = "" if name is None else f" for {name}"
            raise ValueError(f"the funding rates{of} do not cover the trade from {entry} to {exit_}")


