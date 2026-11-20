"""Catch signals that peek into the future.

The test is simple and strict: compute the signal on the full history, then again on the history cut at bar t. A
causal signal gives the same value at t both times. If the value at t changes once later bars exist, the signal used
data it could not have had at t: a centred rolling window, a negative shift, or a normalisation over the whole sample.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Tuple

import numpy as np
import pandas as pd

Signal = Callable[[pd.DataFrame], Any]


@dataclass(frozen=True)
class LookaheadReport:
    checked: int
    leaks: List[Tuple[Any, Any, Any]] = field(default_factory=list)   # (bar label, value on cut data, value on full data)

    @property
    def ok(self) -> bool:
        return not self.leaks

    def summary(self) -> str:
        if self.ok:
            return f"No lookahead found at {self.checked} checked bars."
        label, cut, full = self.leaks[0]
        return (f"Lookahead at {len(self.leaks)} of {self.checked} checked bars. First at {label}: "
                f"{_show(cut)} with data up to that bar, {_show(full)} with the full history.")


def _show(value: Any) -> str:
    """A value as a reader wants to see it: 4 significant digits, no numpy type names."""
    if isinstance(value, tuple):
        return "(" + ", ".join(_show(v) for v in value) + ")"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "NaN" if math.isnan(f) else f"{f:.4g}"


def _last(x: Any) -> Any:
    if isinstance(x, pd.DataFrame):
        return tuple(x.iloc[-1].tolist())
    if isinstance(x, pd.Series):
        return x.iloc[-1]
    return np.asarray(x)[-1]


def _at(x: Any, i: int) -> Any:
    if isinstance(x, pd.DataFrame):
        return tuple(x.iloc[i].tolist())
    if isinstance(x, pd.Series):
        return x.iloc[i]
    return np.asarray(x)[i]


def _same(a: Any, b: Any, rtol: float, atol: float) -> bool:
    if isinstance(a, tuple) or isinstance(b, tuple):
        a, b = tuple(a) if isinstance(a, tuple) else (a,), tuple(b) if isinstance(b, tuple) else (b,)
        return len(a) == len(b) and all(_same(x, y, rtol, atol) for x, y in zip(a, b))
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)


def check_lookahead(signal: Signal, data: pd.DataFrame, points: int = 25, min_history: int = 50,
                    rtol: float = 1e-9, atol: float = 1e-12) -> LookaheadReport:
    """Recompute `signal` on `data` cut at evenly spaced bars and report every bar whose value changes."""
    if len(data) < min_history + 2:
        raise ValueError(f"need more than {min_history + 1} rows of data")
    full = signal(data)
    if len(full) != len(data):
        raise ValueError("the signal must return one value per row of data")
    bars = np.unique(np.linspace(min_history, len(data) - 2, num=max(1, points)).astype(int))
    leaks = []
    for i in bars:
        cut_value, full_value = _last(signal(data.iloc[: i + 1])), _at(full, int(i))
        if not _same(cut_value, full_value, rtol, atol):
            leaks.append((data.index[i], cut_value, full_value))
    return LookaheadReport(checked=len(bars), leaks=leaks)
