import json

import pytest

from backtest_sanity.cli import main


# Column layout from Backtest(...).run()["_trades"].to_csv() in backtesting.py 0.6.6.
def export(tmp_path, rows):
    path = tmp_path / "backtesting.csv"
    path.write_text(
        ",Size,EntryTime,ExitTime,EntryPrice,ExitPrice,Commission\n" + rows,
        encoding="utf-8",
    )
    return str(path)


ROWS = (
    "0,1,2025-01-03 00:00:00+05:30,2025-01-05 00:00:00+05:30,100,110,0\n"
    "1,-1,2025-01-06 00:00:00+05:30,2025-01-08 00:00:00+05:30,100,90,0\n"
)


def run(args):
    lines = []
    return main(args, out=lines.append), "\n".join(lines)


def test_costs_reads_signed_size_and_explicit_fees(tmp_path):
    path = export(tmp_path, ROWS)
    rc, body = run(["costs", "--from-backtesting-py", path, "--fee-bps", "5", "--json"])
    assert rc == 0
    report = json.loads(body)
    assert report["trades"] == 2
    assert report["gross_mean"] == pytest.approx(0.10)
    assert report["net_mean"] == pytest.approx(0.099)


def test_split_uses_utc_exit_time(tmp_path):
    path = export(tmp_path, ROWS)
    rc, body = run([
        "split", "--from-backtesting-py", path, "--fee-bps", "0",
        "--holdout-from", "2025-01-05", "--json",
    ])
    assert rc == 0
    report = json.loads(body)
    assert report["in_sample"]["trades"] == 1
    assert report["out_of_sample"]["trades"] == 1


@pytest.mark.parametrize(("rows", "message"), [
    ("", "no closed trades"),
    (ROWS.replace("0,1,", "0,0,"), "Size must be finite and nonzero"),
    (ROWS.replace("0,1,", "0,,"), "Size must be finite and nonzero"),
    (ROWS.replace("2025-01-03 00:00:00+05:30", "3"), "date/time index"),
    (ROWS.replace("100,110", "100,"), "prices must be finite"),
])
def test_invalid_export_returns_cli_error(tmp_path, rows, message):
    path = export(tmp_path, rows)
    rc, body = run(["costs", "--from-backtesting-py", path, "--fee-bps", "0"])
    assert rc == 2 and message in body


def test_requires_one_source_and_explicit_fee(tmp_path):
    path = export(tmp_path, ROWS)
    source = ["costs", "--from-backtesting-py", path]
    for args, message in [
        (source, "--fee-bps is required"),
        (source + [path, "--fee-bps", "0"], "exactly one"),
        (source + ["--from-freqtrade", path, "--fee-bps", "0"], "exactly one"),
        (source + ["--strategy", "sample", "--fee-bps", "0"], "--strategy only"),
    ]:
        rc, body = run(args)
        assert rc == 2 and message in body
