"""Three honest checks for a trading backtest: costs, out-of-sample results and lookahead."""
from .costs import CostReport, cost_report, funding_cost, load_trades, net_returns
from .lookahead import LookaheadReport, check_lookahead
from .split import PeriodStats, SplitReport, in_vs_out, period_stats

__all__ = ["CostReport", "LookaheadReport", "PeriodStats", "SplitReport", "check_lookahead", "cost_report",
           "funding_cost", "in_vs_out", "load_trades", "net_returns", "period_stats"]
__version__ = "0.1.0"
