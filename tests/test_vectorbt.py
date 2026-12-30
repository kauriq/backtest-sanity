import json
from pathlib import Path

import pandas as pd
import pytest

from backtest_sanity import load_vectorbt
from backtest_sanity.cli import main

# Written by vectorbt 1.2.2: two columns, each with a closed long, a closed short and an open long.
FIXTURE = Path(__file__).parent / "fixtures" / "vectorbt_trades.csv"


def run(argv):
    lines = []
    rc = main(argv, out=lines.append)
    return rc, "\n".join(lines)


def edited(tmp_path, change):
    raw = pd.read_csv(FIXTURE)
    raw = change(raw)
    f = tmp_path / "trades.csv"
    raw.to_csv(f, index=False)
    return f


def test_maps_closed_trades_and_skips_open_ones():
    v = load_vectorbt(FIXTURE, pool_columns=True)
    t = v.trades
    assert len(t) == 4 and v.skipped_open == 2
    assert list(t["side"]) == ["Long", "Short", "Long", "Short"]
    assert list(t["symbol"]) == ["AAA", "AAA", "BBB", "BBB"]
    assert t["entry_time"][0] == pd.Timestamp("2025-01-01", tz="UTC")
    assert t["exit_time"][0] == pd.Timestamp("2025-01-03", tz="UTC")
    assert (t["entry_price"][0], t["exit_price"][0]) == (10.0, 12.0)


def test_unnamed_single_column_has_no_symbol(tmp_path):
    f = edited(tmp_path, lambda r: r[:2].assign(Column=0))
    assert "symbol" not in load_vectorbt(f).trades.columns


def test_named_single_column_keeps_its_symbol(tmp_path):
    f = edited(tmp_path, lambda r: r[:2])
    assert list(load_vectorbt(f).trades["symbol"]) == ["AAA", "AAA"]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.drop(columns="Status"), "missing: Status"),
    (lambda r: r.drop(columns="Column"), "missing: Column"),
    (lambda r: r.assign(Status="Open"), "no closed trades"),
    (lambda r: r.assign(Status="Pending"), "Open or Closed"),
    (lambda r: r.assign(**{"Entry Timestamp": 1}), "datetime index"),
])
def test_rejects_unusable_files(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_vectorbt(edited(tmp_path, change))


def test_cli_costs_and_split():
    rc, text = run(["costs", "--from-vectorbt", str(FIXTURE), "--pool-columns", "--fee-bps", "10"])
    assert rc == 0 and "4 closed trades (2 still open, left out)" in text and "Trades: 4" in text
    rc, text = run(["costs", "--from-vectorbt", str(FIXTURE), "--pool-columns", "--fee-bps", "10", "--json"])
    d = json.loads(text)
    assert rc == 0 and d["skipped_open_trades"] == 2 and d["gross_mean"] == pytest.approx((0.2 - 3 / 11 - 0.1 + 3 / 19) / 4)
    rc, text = run(["split", "--from-vectorbt", str(FIXTURE), "--pool-columns", "--fee-bps", "10", "--holdout-from", "2025-01-05"])
    assert rc == 0 and "Out of sample" in text


def funding_file(tmp_path, symbols, rates, name="f.csv"):
    """Rates every 8 hours over the whole fixture: zero except `rates`, paid on 2 January."""
    times = pd.date_range("2025-01-01", "2025-01-09", freq="8h")
    frames = [pd.DataFrame({"time": times, "symbol": s, "rate": [r if t == pd.Timestamp("2025-01-02") else 0.0
                                                                 for t in times]}) for s, r in zip(symbols, rates)]
    f = tmp_path / name
    pd.concat(frames).to_csv(f, index=False)
    return str(f)


def costs(trades, *extra):
    return run(["costs", "--from-vectorbt", str(trades), "--fee-bps", "0", *extra])


def test_funding_is_matched_by_symbol(tmp_path):
    f = funding_file(tmp_path, ["AAA", "BBB"], [0.01, 0.02])
    rc, text = costs(FIXTURE, "--pool-columns", "--funding", f, "--json")
    assert rc == 0 and json.loads(text)["funding_mean"] == pytest.approx(0.0075)


def test_numeric_columns_match_numeric_funding_symbols(tmp_path):
    trades = edited(tmp_path, lambda r: r.assign(Column=(r["Column"] == "BBB").astype(int)))
    f = funding_file(tmp_path, [0, 1], [0.01, 0.02])
    rc, text = costs(trades, "--pool-columns", "--funding", f, "--json")
    assert rc == 0 and json.loads(text)["funding_mean"] == pytest.approx(0.0075)


def test_trades_without_rates_are_an_error(tmp_path):
    rc, text = costs(FIXTURE, "--pool-columns", "--funding", funding_file(tmp_path, ["AAA"], [0.01]))
    assert rc == 2 and "no rates for: BBB" in text


def test_no_symbol_with_several_funding_symbols_is_an_error(tmp_path):
    trades = edited(tmp_path, lambda r: r[:2].assign(Column=0))
    rc, text = costs(trades, "--funding", funding_file(tmp_path, ["BTC", "ETH"], [0.01, 0.02]))
    assert rc == 2 and "holds several" in text


def test_several_columns_need_pool_columns():
    rc, text = costs(FIXTURE)
    assert rc == 2 and "2 columns (AAA, BBB)" in text


def test_partial_exits_are_one_trade_weighted_by_size(tmp_path):
    # 1 unit out at +10 % and 9 at -10 % of one position: it lost 8 %, not 0 %
    trades = edited(tmp_path, lambda r: r[:2].assign(
        **{"Size": [1, 9], "Position Id": 0, "Entry Timestamp": "2025-01-01", "Direction": "Long", "Avg Entry Price": 100, "Avg Exit Price": [110, 90]}))
    t = load_vectorbt(trades).trades
    assert len(t) == 1 and t["exit_price"][0] == pytest.approx(92.0)
    assert t["entry_time"][0] == pd.Timestamp("2025-01-01", tz="UTC")
    assert t["exit_time"][0] == pd.Timestamp("2025-01-06", tz="UTC")


def test_output_names_fee_and_funding_source():
    rc, text = costs(FIXTURE, "--pool-columns")
    assert rc == 0 and "Fee per side: 0.00 bps" in text and "funding from none" in text
    d = json.loads(costs(FIXTURE, "--pool-columns", "--json")[1])
    assert d["fee_bps_used"] == 0 and d["fee_from"] == "--fee-bps"


@pytest.mark.parametrize("column, value, message", [
    ("Entry Timestamp", None, "no Entry Timestamp"),
    ("Exit Timestamp", None, "no Exit Timestamp"),
    ("Avg Entry Price", float("inf"), "finite"),
    ("Avg Exit Price", float("inf"), "finite"),
    ("Size", float("inf"), "finite"),
])
def test_rejects_missing_times_and_infinite_numbers(tmp_path, column, value, message):
    def change(r):
        r[column] = r[column].astype(object)
        r.loc[0, column] = value
        return r
    with pytest.raises(ValueError, match=message):
        load_vectorbt(edited(tmp_path, change), pool_columns=True)


def test_rejects_a_number_date_beside_an_open_row_with_a_text_date(tmp_path):
    def change(r):
        r = r[r["Column"] == "AAA"].astype({"Entry Timestamp": object})
        r.loc[0, "Entry Timestamp"] = 20250101
        return r
    with pytest.raises(ValueError, match="datetime index"):
        load_vectorbt(edited(tmp_path, change))


@pytest.mark.parametrize("symbol", ["001", "NA"])
def test_symbols_are_read_as_text(tmp_path, symbol):
    trades = edited(tmp_path, lambda r: r[:2].assign(Column=symbol))
    assert list(load_vectorbt(trades).trades["symbol"]) == [symbol, symbol]
    f = funding_file(tmp_path, [symbol, "other"], [0.01, 0.5])
    rc, text = costs(trades, "--funding", f, "--json")
    # the long pays 1 % on 2 January; the short opens later and pays nothing
    assert rc == 0 and json.loads(text)["funding_mean"] == pytest.approx(0.005)


@pytest.mark.parametrize("changes, message", [
    ({"Position Id": [None, None]}, "no Position Id"),
    ({"Position Id": 0, "Direction": ["Long", "Short"]}, "different directions"),
    ({"Position Id": 0, "Exit Timestamp": ["2025-01-09", "2025-01-02"]}, "exits before it enters"),
])
def test_rejects_bad_rows_before_combining_them(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_vectorbt(edited(tmp_path, lambda r: r[:2].assign(**changes)))


def test_reads_whole_and_fractional_seconds_in_one_column(tmp_path):
    times = ["2025-01-01 00:00:00+00:00", "2025-01-01 00:00:00.123000+00:00"]
    f = edited(tmp_path, lambda r: r[:2].assign(Column=["AAA", "BBB"], **{"Entry Timestamp": times}))
    assert load_vectorbt(f, pool_columns=True).trades["entry_time"][1] == pd.Timestamp(times[1])


def broken(raw, how):
    if how == "symbol header":
        return raw.rename(columns={"symbol": "pair"})
    if how == "no symbol":
        return raw[raw["symbol"] == "AAA"].drop(columns="symbol")
    if how == "epoch":
        return raw.assign(time=1735689600000)
    if how == "blank time":
        return raw.assign(time=raw["time"].where(raw.index != 0))
    if how == "duplicate":
        return pd.concat([raw, raw])
    if how == "wrong period":
        return raw.assign(time=raw["time"].str.replace("2025", "2024"))
    if how == "stops early":
        return raw[raw["time"] < "2025-01-03"]
    if how == "blank rate":
        return raw.assign(rate=raw["rate"].where(raw.index != 0))
    return raw.assign(rate=float("inf"))


@pytest.mark.parametrize("how, message", [
    ("symbol header", "named symbol"), ("no symbol", "named symbol"), ("epoch", "must be dates"),
    ("blank time", "must be dates"), ("duplicate", "two rates"), ("wrong period", "do not cover"),
    ("stops early", "do not cover"), ("blank rate", "finite"), ("infinite rate", "finite"),
])
def test_rejects_bad_funding_files(tmp_path, how, message):
    good = funding_file(tmp_path, ["AAA", "BBB"], [0.01, 0.02])
    broken(pd.read_csv(good), how).to_csv(good, index=False)
    rc, text = costs(FIXTURE, "--pool-columns", "--funding", good)
    assert rc == 2 and message in text


def test_a_partly_closed_position_is_left_out(tmp_path):
    trades = edited(tmp_path, lambda r: r[:3].assign(**{"Position Id": [0, 1, 1], "Status": ["Closed", "Closed", "Open"]}))
    v = load_vectorbt(trades)
    assert len(v.trades) == 1 and v.skipped_open == 1 and v.skipped_exits == 1
    assert "1 still open, left out with 1 partial exits" in costs(trades)[1]


def test_each_partial_exit_pays_funding_to_its_own_exit(tmp_path):
    # 9 of 10 units leave on 3 January, the last on 6 January; a rate on 5 January is paid by that one unit only
    trades = edited(tmp_path, lambda r: r[:2].assign(**{
        "Position Id": 0, "Direction": "Long", "Size": [9, 1], "Avg Entry Price": 100,
        "Entry Timestamp": "2025-01-01", "Exit Timestamp": ["2025-01-03", "2025-01-06"]}))
    f = funding_file(tmp_path, ["AAA"], [0.0])
    raw = pd.read_csv(f)
    raw.loc[raw["time"] == "2025-01-05 00:00:00", "rate"] = 0.01
    raw.to_csv(f, index=False)
    assert json.loads(costs(trades, "--funding", f, "--json")[1])["funding_mean"] == pytest.approx(0.001)


def test_overlapping_positions_under_one_name_are_refused(tmp_path):
    trades = edited(tmp_path, lambda r: r.assign(Column="BTC"))
    with pytest.raises(ValueError, match="overlap"):
        load_vectorbt(trades)


@pytest.mark.parametrize("changes, message", [
    ({"Exit Trade Id": 0}, "blank or repeated"),
    ({"Exit Trade Id": [0, None]}, "blank or repeated"),
    ({"Position Id": 0, "Direction": "Long"}, "different entry times"),
])
def test_rejects_merged_position_ids(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_vectorbt(edited(tmp_path, lambda r: r[:2].assign(**changes)))


def test_output_lists_pooled_columns():
    assert "Pooled 2 columns: AAA (2 trades), BBB (2 trades)" in costs(FIXTURE, "--pool-columns")[1]
    d = json.loads(costs(FIXTURE, "--pool-columns", "--json")[1])
    assert d["pooled_columns"] == {"AAA": 2, "BBB": 2}


def test_funding_output_states_the_scale_in_limit(tmp_path):
    f = funding_file(tmp_path, ["AAA", "BBB"], [0.01, 0.02])
    assert "from its first entry" in costs(FIXTURE, "--pool-columns", "--funding", f)[1]
    assert "from its first entry" not in costs(FIXTURE, "--pool-columns")[1]


def test_split_warns_about_positions_across_the_date(tmp_path):
    trades = edited(tmp_path, lambda r: r[:2].assign(**{
        "Position Id": 0, "Direction": "Long", "Entry Timestamp": "2025-01-01",
        "Exit Timestamp": ["2025-01-03", "2025-01-06"]}))
    args = ["split", "--from-vectorbt", str(trades), "--fee-bps", "0", "--holdout-from"]
    assert "1 position(s) had exits both before and after" in run(args + ["2025-01-05"])[1]
    assert "had exits both" not in run(args + ["2025-01-02"])[1]
    assert json.loads(run(args + ["2025-01-05", "--json"])[1])["positions_straddling_holdout"] == 1


def test_cli_input_errors():
    rc, text = run(["costs", "--from-vectorbt", str(FIXTURE)])
    assert rc == 2 and "--fee-bps is required" in text
    rc, text = run(["costs", "--from-vectorbt", str(FIXTURE), "--from-freqtrade", "x", "--fee-bps", "1"])
    assert rc == 2 and "one of them" in text
    rc, text = run(["costs", "--from-vectorbt", str(FIXTURE), "--pool-columns", "--fee-bps", "1", "--strategy", "S"])
    assert rc == 2 and "only applies with --from-freqtrade" in text
