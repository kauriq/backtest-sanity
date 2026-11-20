"""Compare a strategy's trades before and after a hold-out date you chose before looking at the results."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

import pandas as pd

MIN_OUT_OF_SAMPLE = 30          # fewer trades than this after the hold-out date cannot tell an edge from luck
T_STAT_NOISE = 2.0              # |t| below this: the average is within about two standard errors of zero


@dataclass(frozen=True)
class PeriodStats:
    trades: int
    mean: float
    std: float
    win_rate: float
    t_stat: Optional[float]


@dataclass(frozen=True)
class SplitReport:
    holdout_from: str
    in_sample: PeriodStats
    out_of_sample: PeriodStats
    findings: List[str]

    def as_dict(self) -> dict:
        return asdict(self)


def period_stats(r: pd.Series) -> PeriodStats:
    """Count, mean, standard deviation, win rate and t-statistic of the mean of one set of returns."""
    r = pd.to_numeric(r, errors="raise").dropna().astype(float)
    n = len(r)
    if n == 0:
        return PeriodStats(0, math.nan, math.nan, math.nan, None)
    std = float(r.std(ddof=1)) if n > 1 else math.nan
    t = float(r.mean()) / (std / math.sqrt(n)) if n > 1 and std > 0 else None
    return PeriodStats(n, float(r.mean()), std, float((r > 0).mean()), t)


def in_vs_out(net: pd.DataFrame, holdout_from: str, column: str = "net", time_column: str = "exit_time") -> SplitReport:
    """Stats of the trades closed before the hold-out date and from it on, with plain-language findings."""
    when = pd.to_datetime(net[time_column], utc=True)
    cut = pd.Timestamp(holdout_from)
    cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut.tz_convert("UTC")
    ins, outs = period_stats(net.loc[when < cut, column]), period_stats(net.loc[when >= cut, column])
    findings: List[str] = []
    if ins.trades == 0:
        findings.append("No trades before the hold-out date: nothing to compare against.")
    if outs.trades < MIN_OUT_OF_SAMPLE:
        findings.append(f"Only {outs.trades} trades after the hold-out date; at least {MIN_OUT_OF_SAMPLE} are needed "
                        "before the out-of-sample result means much.")
    if ins.trades and outs.trades:
        if ins.mean > 0 >= outs.mean:
            findings.append("The edge disappears out of sample: positive before the hold-out date, zero or negative "
                            "after it.")
        elif ins.mean > 0 and outs.mean > 0:
            kept = outs.mean / ins.mean
            if kept < 0.5:
                findings.append(f"Out of sample keeps only {kept:.0%} of the in-sample average return.")
        if outs.t_stat is None or abs(outs.t_stat) < T_STAT_NOISE:
            findings.append("Out of sample, the average return cannot be told apart from zero "
                            f"(|t| below {T_STAT_NOISE:g}).")
    if not findings:
        findings.append("No warning: the out-of-sample result is in line with the in-sample one. That is necessary, "
                        "not sufficient; it does not predict future results.")
    return SplitReport(str(cut.date()), ins, outs, findings)
