"""Write examples/trades.csv and examples/funding.csv: a made-up strategy that looks good until costs and a
hold-out period are applied. Symbols are fake on purpose. Run: python examples/make_example.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(42)

rows = []
start = pd.Timestamp("2025-01-01", tz="UTC")
for i in range(240):
    entry = start + pd.Timedelta(hours=18 * i)
    exit_ = entry + pd.Timedelta(hours=16)
    side = "long" if rng.random() < 0.7 else "short"
    edge = 0.0018 if entry < pd.Timestamp("2025-06-01", tz="UTC") else -0.0002   # the "edge" fades after May
    move = edge + 0.006 * rng.standard_normal()
    entry_price = round(100 * float(np.exp(0.0005 * i)), 4)
    exit_price = round(entry_price * (1 + (move if side == "long" else -move)), 4)
    rows.append((entry, exit_, "AAAUSDT", side, entry_price, exit_price))
pd.DataFrame(rows, columns=["entry_time", "exit_time", "symbol", "side", "entry_price", "exit_price"]).to_csv(
    HERE / "trades.csv", index=False)

times = pd.date_range("2025-01-01", "2025-07-31", freq="8h", tz="UTC")
rates = np.round(0.0001 + 0.00005 * rng.standard_normal(len(times)), 6)        # longs usually pay
pd.DataFrame({"time": times, "symbol": "AAAUSDT", "rate": rates}).to_csv(HERE / "funding.csv", index=False)
print(f"wrote {len(rows)} trades and {len(times)} funding events to {HERE}")
