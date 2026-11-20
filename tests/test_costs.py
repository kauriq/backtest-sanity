import pandas as pd
import pytest

from backtest_sanity import cost_report, funding_cost, load_trades, net_returns


def trades(*rows, symbol=None):
    df = pd.DataFrame(rows, columns=["entry_time", "exit_time", "side", "entry_price", "exit_price"])
    if symbol is not None:
        df["symbol"] = symbol
    return df


def test_gross_and_net_for_long_and_short():
    t = trades(("2025-01-01 00:00", "2025-01-01 04:00", "long", 100, 101),
               ("2025-01-02 00:00", "2025-01-02 04:00", "short", 100, 99))
    n = net_returns(t, fee_bps=4, slippage_bps=1)
    assert n["gross"].tolist() == pytest.approx([0.01, 0.01])
    assert n["fees"].tolist() == pytest.approx([0.001, 0.001])          # 2 sides x (4 + 1) bps
    assert n["net"].tolist() == pytest.approx([0.009, 0.009])


@pytest.mark.parametrize("side, sign", [("LONG", 1), ("buy", 1), (1, 1), ("1", 1), ("Short", -1), ("sell", -1),
                                        (-1, -1), ("-1", -1)])
def test_side_spellings(side, sign):
    t = load_trades(trades(("2025-01-01", "2025-01-02", side, 100, 110)))
    assert t["side"].iloc[0] == sign


@pytest.mark.parametrize("bad, message", [
    (trades(("2025-01-01", "2025-01-02", "flat", 100, 110)), "side must be"),
    (trades(("2025-01-02", "2025-01-01", "long", 100, 110)), "exits before it enters"),
    (trades(("2025-01-01", "2025-01-02", "long", 0, 110)), "must be positive"),
    (pd.DataFrame({"entry_time": ["2025-01-01"]}), "missing"),
])
def test_bad_trades_are_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        load_trades(bad)


def test_negative_costs_are_refused():
    with pytest.raises(ValueError):
        net_returns(trades(("2025-01-01", "2025-01-02", "long", 100, 110)), fee_bps=-1)


def test_funding_counts_events_after_entry_up_to_and_including_exit():
    t = load_trades(trades(("2025-01-01 00:00", "2025-01-01 16:00", "long", 100, 100),
                           ("2025-01-01 00:00", "2025-01-01 16:00", "short", 100, 100)))
    f = pd.DataFrame({"time": ["2025-01-01 00:00", "2025-01-01 08:00", "2025-01-01 16:00", "2025-01-02 00:00"],
                      "rate": [0.5, 0.0001, 0.0002, 0.9]})
    # the event at entry (00:00) and the one after exit are not paid; 08:00 and 16:00 are
    assert funding_cost(t, f).tolist() == pytest.approx([0.0003, -0.0003])


def test_funding_is_matched_by_symbol():
    t = load_trades(pd.concat([trades(("2025-01-01 00:00", "2025-01-01 09:00", "long", 100, 100), symbol="AAAUSDT"),
                               trades(("2025-01-01 00:00", "2025-01-01 09:00", "long", 100, 100), symbol="BBBUSDT")],
                              ignore_index=True))
    f = pd.DataFrame({"time": ["2025-01-01 08:00", "2025-01-01 08:00"], "rate": [0.001, -0.002],
                      "symbol": ["AAAUSDT", "BBBUSDT"]})
    assert funding_cost(t, f).tolist() == pytest.approx([0.001, -0.002])


def test_report_and_break_even_fee():
    t = trades(("2025-01-01", "2025-01-02", "long", 100, 101), ("2025-01-03", "2025-01-04", "long", 100, 101))
    r = cost_report(net_returns(t, fee_bps=10, slippage_bps=5), slippage_bps=5)
    assert r.trades == 2 and r.gross_mean == pytest.approx(0.01) and r.net_mean == pytest.approx(0.007)
    assert r.cost_share == pytest.approx(0.3) and r.breakeven_fee_bps == pytest.approx(45.0)
    at_breakeven = cost_report(net_returns(t, fee_bps=r.breakeven_fee_bps, slippage_bps=5), slippage_bps=5)
    assert at_breakeven.net_mean == pytest.approx(0.0, abs=1e-12)


def test_no_positive_edge_has_no_cost_share():
    t = trades(("2025-01-01", "2025-01-02", "long", 100, 99))
    assert cost_report(net_returns(t, fee_bps=4)).cost_share is None
