import json
import zipfile

import pandas as pd
import pytest

from backtest_sanity import load_freqtrade, net_returns
from backtest_sanity.cli import main

T0 = pd.Timestamp("2025-01-01 00:00", tz="UTC")


def ft_trade(i, is_short=False, open_rate=100.0, close_rate=101.0, amount=1.0, funding_fees=0.0, is_open=False,
             with_ts=True):
    """One trade dict shaped like Freqtrade's backtest export (BT_DATA_COLUMNS subset)."""
    o, c = T0 + pd.Timedelta(days=i), T0 + pd.Timedelta(days=i, hours=8)
    t = {"pair": "BTC/USDT:USDT", "is_short": is_short, "open_date": o.strftime("%Y-%m-%d %H:%M:%S+00:00"),
         "close_date": None if is_open else c.strftime("%Y-%m-%d %H:%M:%S+00:00"),
         "open_rate": open_rate, "close_rate": None if is_open else close_rate, "amount": amount,
         "stake_amount": open_rate * amount, "fee_open": 0.0005, "fee_close": 0.0005, "profit_ratio": 0.0,
         "profit_abs": 0.0, "funding_fees": funding_fees, "leverage": 1.0, "is_open": is_open,
         "exit_reason": "roi"}
    if with_ts:
        t["open_timestamp"] = int(o.timestamp() * 1000)
        t["close_timestamp"] = None if is_open else int(c.timestamp() * 1000)
    return t


def stats(strategies):
    return {"strategy": {name: {"trades": trades} for name, trades in strategies.items()},
            "strategy_comparison": [{"key": name} for name in strategies]}


def write_zip(directory, name, data, last=True):
    zp = directory / f"{name}.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(f"{name}.json", json.dumps(data))
        z.writestr(f"{name}_config.json", "{}")
    if last:
        (directory / ".last_result.json").write_text(json.dumps({"latest_backtest": zp.name}))
    return zp


def test_zip_maps_trades_fee_and_funding(tmp_path):
    trades = [ft_trade(0), ft_trade(1, is_short=True, close_rate=99.0, funding_fees=-0.5), ft_trade(2, is_open=True)]
    zp = write_zip(tmp_path, "backtest-result-2025-02-01_10-00-00", stats({"MyStrat": trades}))
    ft = load_freqtrade(zp)
    t = ft.trades
    assert ft.strategy == "MyStrat" and ft.skipped_open == 1 and len(t) == 2
    assert ft.fee_bps == pytest.approx(5.0)
    assert list(t["side"]) == ["long", "short"]
    assert t["entry_time"][0] == T0 and t["exit_time"][0] == T0 + pd.Timedelta(hours=8)
    assert t["funding_paid"][0] == 0.0
    assert t["funding_paid"][1] == pytest.approx(0.005)          # paid 0.5 on a notional of 100
    assert t["symbol"][0] == "BTC/USDT:USDT"


def test_received_funding_lowers_cost(tmp_path):
    zp = write_zip(tmp_path, "backtest-result-x", stats({"S": [ft_trade(0, funding_fees=0.2)]}))
    assert load_freqtrade(zp).trades["funding_paid"][0] == pytest.approx(-0.002)


def test_directory_uses_last_result_and_dates_without_timestamps(tmp_path):
    write_zip(tmp_path, "backtest-result-2025-01-01_00-00-00", stats({"Old": [ft_trade(0)]}), last=False)
    write_zip(tmp_path, "backtest-result-2025-03-01_00-00-00", stats({"New": [ft_trade(0, with_ts=False)]}))
    ft = load_freqtrade(tmp_path)
    assert ft.strategy == "New" and ft.trades["entry_time"][0] == T0


def test_directory_without_last_result_takes_the_newest(tmp_path):
    write_zip(tmp_path, "backtest-result-2025-01-01_00-00-00", stats({"Old": [ft_trade(0)]}), last=False)
    write_zip(tmp_path, "backtest-result-2025-03-01_00-00-00", stats({"New": [ft_trade(0)]}), last=False)
    assert load_freqtrade(tmp_path).strategy == "New"


def test_plain_json_and_strategy_choice(tmp_path):
    f = tmp_path / "backtest-result-a.json"
    f.write_text(json.dumps(stats({"A": [ft_trade(0)], "B": [ft_trade(0), ft_trade(1)]})))
    with pytest.raises(ValueError, match="pick one with --strategy"):
        load_freqtrade(f)
    assert len(load_freqtrade(f, "B").trades) == 2
    with pytest.raises(ValueError, match="is not in"):
        load_freqtrade(f, "C")


def test_rejects_files_that_are_not_freqtrade_results(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps([{"pair": "BTC/USDT"}]))
    with pytest.raises(ValueError, match="not a Freqtrade backtest result"):
        load_freqtrade(f)
    zp = tmp_path / "backtest-result-y.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("other.json", "{}")
    with pytest.raises(ValueError, match="has no backtest-result-y.json"):
        load_freqtrade(zp)
    with pytest.raises(ValueError, match="does not exist"):
        load_freqtrade(tmp_path / "missing.zip")
    with pytest.raises(ValueError, match="no closed trades"):
        load_freqtrade(write_zip(tmp_path, "backtest-result-z", stats({"S": [ft_trade(0, is_open=True)]})))


def test_net_returns_uses_funding_paid_unless_a_table_is_given():
    trades = pd.DataFrame({"entry_time": [T0], "exit_time": [T0 + pd.Timedelta(hours=8)], "side": ["long"],
                           "entry_price": [100.0], "exit_price": [101.0], "funding_paid": [0.003]})
    assert net_returns(trades, 0)["funding"][0] == pytest.approx(0.003)
    table = pd.DataFrame({"time": [T0 + pd.Timedelta(hours=4)], "rate": [0.0001]})
    assert net_returns(trades, 0, funding=table)["funding"][0] == pytest.approx(0.0001)


def run(argv):
    lines = []
    rc = main(argv, out=lines.append)
    return rc, "\n".join(lines)


def test_cli_from_freqtrade_uses_the_backtest_fee_by_default(tmp_path):
    zp = write_zip(tmp_path, "backtest-result-cli", stats({"S": [ft_trade(i) for i in range(5)]}))
    rc, text = run(["costs", "--from-freqtrade", str(zp)])
    assert rc == 0 and "strategy S: 5 closed trades" in text and "5.00 bps (from the backtest)" in text
    rc, text = run(["costs", "--from-freqtrade", str(tmp_path), "--fee-bps", "2", "--json"])
    d = json.loads(text)
    assert rc == 0 and d["fee_bps_used"] == 2 and d["fee_from"] == "--fee-bps" and d["fees_mean"] == pytest.approx(4e-4)
    rc, text = run(["split", "--from-freqtrade", str(zp), "--holdout-from", "2025-01-03"])
    assert rc == 0 and "Out of sample" in text


def test_cli_input_errors(tmp_path):
    zp = write_zip(tmp_path, "backtest-result-e", stats({"S": [ft_trade(0)]}))
    csv = tmp_path / "t.csv"
    pd.DataFrame({"entry_time": [T0], "exit_time": [T0], "side": ["long"], "entry_price": [1], "exit_price": [1]}
                 ).to_csv(csv, index=False)
    assert run(["costs"])[0] == 2
    assert run(["costs", str(csv), "--from-freqtrade", str(zp), "--fee-bps", "1"])[0] == 2
    rc, text = run(["costs", str(csv)])
    assert rc == 2 and "--fee-bps is required" in text
    rc, text = run(["costs", str(csv), "--fee-bps", "1", "--strategy", "S"])
    assert rc == 2 and "only applies with --from-freqtrade" in text
