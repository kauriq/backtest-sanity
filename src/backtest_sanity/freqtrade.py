"""Read a Freqtrade backtest result as a backtest-sanity trade list.

Accepted input: the results directory (the run named in its .last_result.json, else the newest
backtest-result-*), a backtest-result-*.zip as Freqtrade writes it, or the .json stats file inside it.

Only closed trades are used. Times come from open_timestamp / close_timestamp (milliseconds, UTC) when the file has
them, else from open_date / close_date. Funding comes from each trade's funding_fees, which Freqtrade keeps in the
stake currency with positive = received and negative = paid; it becomes funding_paid, a fraction of the entry
notional (open_rate x amount), positive = paid. Returns stay per unit of notional, before leverage.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pandas as pd

LAST_RESULT = ".last_result.json"


@dataclass(frozen=True)
class FreqtradeTrades:
    trades: pd.DataFrame            # entry_time, exit_time, side, entry_price, exit_price, symbol, funding_paid
    strategy: str
    source: str                     # the file actually read
    fee_bps: Optional[float]        # average fee per side the backtest assumed (fee_open, fee_close), in bps
    skipped_open: int               # trades still open at the end of the backtest, left out


def _result_file(path: Path) -> Path:
    """The result file to read for a path that is a file or a Freqtrade results directory."""
    if path.is_dir():
        last = path / LAST_RESULT
        if last.is_file():
            name = json.loads(last.read_text(encoding="utf-8")).get("latest_backtest")
            if name and (path / name).is_file():
                return path / name
        found = sorted([p for p in path.glob("backtest-result-*.zip")]
                       + [p for p in path.glob("backtest-result-*.json") if not p.name.endswith(".meta.json")])
        if not found:
            raise ValueError(f"no backtest-result-*.zip or .json in {path}")
        return found[-1]
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    return path


def _read_stats(f: Path) -> dict:
    """The stats JSON of a result file (from inside the zip when it is one)."""
    if f.suffix == ".zip":
        member = f.with_suffix(".json").name
        with zipfile.ZipFile(f) as z:
            if member not in z.namelist():
                raise ValueError(f"{f.name} has no {member} inside: is it a Freqtrade backtest result?")
            data = json.loads(z.read(member).decode("utf-8"))
    else:
        data = json.loads(f.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("strategy"), dict):
        raise ValueError(f"{f.name} is not a Freqtrade backtest result (no 'strategy' section)")
    return data


def _times(raw: pd.DataFrame, ts: str, date: str) -> pd.Series:
    """UTC times from the millisecond timestamp column when it is complete, else from the date column."""
    if ts in raw.columns and raw[ts].notna().all():
        return pd.to_datetime(raw[ts].astype("int64"), unit="ms", utc=True)
    if date not in raw.columns:
        raise ValueError(f"trades have neither {ts} nor {date}")
    return pd.to_datetime(raw[date], utc=True)


def load_freqtrade(path: Union[str, Path], strategy: Optional[str] = None) -> FreqtradeTrades:
    """Closed trades of one strategy from a Freqtrade backtest result, in backtest-sanity's trade columns."""
    f = _result_file(Path(path))
    data = _read_stats(f)
    names = sorted(data["strategy"])
    if strategy is None:
        if len(names) != 1:
            raise ValueError(f"{f.name} holds {len(names)} strategies ({', '.join(names)}): pick one with --strategy")
        strategy = names[0]
    if strategy not in data["strategy"]:
        raise ValueError(f"strategy {strategy!r} is not in {f.name}; it holds: {', '.join(names)}")
    rows = data["strategy"][strategy].get("trades") or []
    closed = [t for t in rows if not t.get("is_open") and t.get("close_rate")]
    if not closed:
        raise ValueError(f"no closed trades for {strategy} in {f.name}")
    raw = pd.DataFrame(closed)
    for col in ("pair", "open_rate", "close_rate"):
        if col not in raw.columns:
            raise ValueError(f"trades in {f.name} have no {col} column")
    is_short = raw["is_short"].fillna(False).astype(bool) if "is_short" in raw.columns else False
    open_rate = pd.to_numeric(raw["open_rate"], errors="raise").astype(float)
    amount = pd.to_numeric(raw["amount"], errors="coerce").fillna(0.0) if "amount" in raw.columns else 0.0
    funding_fees = (pd.to_numeric(raw["funding_fees"], errors="coerce").fillna(0.0)
                    if "funding_fees" in raw.columns else 0.0)
    notional = open_rate * amount
    paid = (-funding_fees / notional).where(notional > 0, 0.0) if isinstance(notional, pd.Series) else 0.0
    trades = pd.DataFrame({
        "entry_time": _times(raw, "open_timestamp", "open_date"),
        "exit_time": _times(raw, "close_timestamp", "close_date"),
        "side": pd.Series(is_short, index=raw.index).map({True: "short", False: "long"}),
        "entry_price": open_rate,
        "exit_price": pd.to_numeric(raw["close_rate"], errors="raise").astype(float),
        "symbol": raw["pair"].astype(str),
        "funding_paid": paid,
    })
    fees = pd.concat([pd.to_numeric(raw[c], errors="coerce") for c in ("fee_open", "fee_close") if c in raw.columns],
                     ignore_index=True) if {"fee_open", "fee_close"} & set(raw.columns) else pd.Series(dtype=float)
    fees = fees.dropna()
    fee_bps = float(fees.mean() * 1e4) if len(fees) else None
    return FreqtradeTrades(trades=trades, strategy=strategy, source=str(f), fee_bps=fee_bps,
                           skipped_open=len(rows) - len(closed))
