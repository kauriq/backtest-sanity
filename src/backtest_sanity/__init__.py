"""Three honest checks for a trading backtest: costs, out-of-sample results and lookahead."""
from .costs import CostReport, cost_report, funding_cost, load_trades, net_returns
from .freqtrade import FreqtradeTrades, load_freqtrade
from .lookahead import LookaheadReport, check_lookahead
from .split import PeriodStats, SplitReport, in_vs_out, period_stats
from .vectorbt import VectorbtTrades, load_vectorbt

__all__ = ["CostReport", "FreqtradeTrades", "LookaheadReport", "PeriodStats", "SplitReport", "VectorbtTrades",
           "check_lookahead",
           "cost_report", "funding_cost", "in_vs_out", "load_freqtrade", "load_trades",
           "load_vectorbt", "net_returns", "period_stats"]
__version__ = "0.2.1"
