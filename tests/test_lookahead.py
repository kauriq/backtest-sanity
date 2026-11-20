import numpy as np
import pandas as pd
import pytest

from backtest_sanity import check_lookahead


@pytest.fixture
def bars():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(400)))
    return pd.DataFrame({"close": close}, index=pd.date_range("2025-01-01", periods=400, freq="h", tz="UTC"))


def test_causal_signals_pass(bars):
    sma = lambda d: (d["close"] > d["close"].rolling(20).mean()).astype(int)
    ema = lambda d: d["close"].ewm(span=10, adjust=False).mean()
    two_cols = lambda d: pd.DataFrame({"fast": d["close"].rolling(5).mean(), "slow": d["close"].rolling(30).mean()})
    for signal in (sma, ema, two_cols):
        r = check_lookahead(signal, bars)
        assert r.ok and r.checked > 10, r.summary()


@pytest.mark.parametrize("leaky", [
    lambda d: d["close"].shift(-1) > d["close"],                                   # tomorrow's price
    lambda d: d["close"].rolling(21, center=True).mean(),                          # centred window
    lambda d: (d["close"] - d["close"].mean()) / d["close"].std(),                 # whole-sample z-score
    lambda d: d["close"] / d["close"].iloc[-1],                                    # the last price of the sample
])
def test_leaky_signals_are_caught(bars, leaky):
    r = check_lookahead(leaky, bars)
    assert not r.ok and "Lookahead at" in r.summary()


def test_a_leak_that_never_changes_a_checked_value_is_not_seen(bars):
    # documented limit: the check sees a leak only when future data changes the signal's value at a checked bar
    r = check_lookahead(lambda d: d["close"] > d["close"].max() * 10, bars)
    assert r.ok


def test_summary_shows_plain_numbers(bars):
    text = check_lookahead(lambda d: d["close"] / d["close"].iloc[-1], bars).summary()
    assert "np.float64" not in text and "with the full history" in text
    two = check_lookahead(lambda d: pd.DataFrame({"a": d["close"] / d["close"].iloc[-1], "b": 1.0}), bars).summary()
    assert "np." not in two and ", 1)" in two


def test_signal_must_return_one_value_per_row(bars):
    with pytest.raises(ValueError, match="one value per row"):
        check_lookahead(lambda d: d["close"].iloc[:-1], bars)


def test_too_little_data_is_refused(bars):
    with pytest.raises(ValueError, match="need more than"):
        check_lookahead(lambda d: d["close"], bars.iloc[:30])
