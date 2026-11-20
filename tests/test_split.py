import numpy as np
import pandas as pd
import pytest

from backtest_sanity import in_vs_out, period_stats


def frame(returns_before, returns_after, cut="2025-07-01"):
    before = pd.date_range("2025-01-01", periods=len(returns_before), freq="D", tz="UTC")
    after = pd.date_range(cut, periods=len(returns_after), freq="D", tz="UTC")
    return pd.DataFrame({"exit_time": list(before) + list(after), "net": list(returns_before) + list(returns_after)})


def test_period_stats():
    s = period_stats(pd.Series([0.01, -0.01, 0.02, 0.0]))
    assert s.trades == 4 and s.mean == pytest.approx(0.005) and s.win_rate == pytest.approx(0.5)
    assert s.t_stat == pytest.approx(0.005 / (np.std([0.01, -0.01, 0.02, 0.0], ddof=1) / 2))
    assert period_stats(pd.Series([], dtype=float)).trades == 0


def test_edge_that_disappears_out_of_sample_is_flagged():
    rng = np.random.default_rng(1)
    r = in_vs_out(frame(0.004 + 0.001 * rng.standard_normal(120), -0.001 + 0.001 * rng.standard_normal(60)),
                  "2025-07-01")
    assert r.in_sample.trades == 120 and r.out_of_sample.trades == 60
    assert any("disappears out of sample" in f for f in r.findings)


def test_too_few_out_of_sample_trades_are_flagged():
    r = in_vs_out(frame([0.01] * 50 + [0.02] * 50, [0.01] * 10), "2025-07-01")
    assert any("Only 10 trades" in f for f in r.findings)


def test_shrinking_and_noisy_edges_are_flagged():
    rng = np.random.default_rng(2)
    r = in_vs_out(frame(0.01 + 0.002 * rng.standard_normal(100), 0.001 + 0.02 * rng.standard_normal(40)),
                  "2025-07-01")
    text = " ".join(r.findings)
    assert "keeps only" in text and "cannot be told apart from zero" in text


def test_consistent_result_gets_no_warning_but_no_promise_either():
    rng = np.random.default_rng(3)
    r = in_vs_out(frame(0.01 + 0.002 * rng.standard_normal(100), 0.01 + 0.002 * rng.standard_normal(60)),
                  "2025-07-01")
    assert len(r.findings) == 1 and "does not predict future results" in r.findings[0]


def test_holdout_date_with_timezone_is_accepted():
    r = in_vs_out(frame([0.01] * 40, [0.01] * 40), "2025-07-01T00:00:00+00:00")
    assert r.holdout_from == "2025-07-01" and r.out_of_sample.trades == 40
