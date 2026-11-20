import json

import pandas as pd

from backtest_sanity.cli import main


def write_trades(path, n_before=60, n_after=40):
    rows = []
    for i in range(n_before + n_after):
        day = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=i)
        exit_price = 101 if i < n_before else 99.9
        rows.append((day, day + pd.Timedelta(hours=8), "long", 100, exit_price))
    pd.DataFrame(rows, columns=["entry_time", "exit_time", "side", "entry_price", "exit_price"]).to_csv(path, index=False)
    return path


def run(argv):
    lines = []
    rc = main(argv, out=lines.append)
    return rc, "\n".join(lines)


def test_costs_text_and_json(tmp_path):
    f = write_trades(tmp_path / "t.csv")
    rc, text = run(["costs", str(f), "--fee-bps", "4", "--slippage-bps", "1"])
    assert rc == 0 and "Trades: 100" in text and "Break-even fee per side" in text and "not trading advice" in text
    rc, text = run(["costs", str(f), "--fee-bps", "4", "--json"])
    assert rc == 0 and json.loads(text)["trades"] == 100


def test_split_reports_the_edge_that_vanished(tmp_path):
    f = write_trades(tmp_path / "t.csv")
    rc, text = run(["split", str(f), "--fee-bps", "4", "--holdout-from", "2025-03-02"])
    assert rc == 0 and "Out of sample" in text and "disappears out of sample" in text


def test_funding_file_is_used(tmp_path):
    f = write_trades(tmp_path / "t.csv", 2, 0)
    fund = tmp_path / "f.csv"
    pd.DataFrame({"time": ["2025-01-01 08:00", "2025-01-02 08:00"], "rate": [0.001, 0.001]}).to_csv(fund, index=False)
    rc, text = run(["costs", str(f), "--fee-bps", "0", "--funding", str(fund), "--json"])
    assert rc == 0 and json.loads(text)["funding_mean"] == 0.001


def test_bad_input_returns_2(tmp_path):
    rc, text = run(["costs", str(tmp_path / "missing.csv"), "--fee-bps", "4"])
    assert rc == 2 and text.startswith("error:")
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    rc, text = run(["costs", str(bad), "--fee-bps", "4"])
    assert rc == 2 and "missing" in text
