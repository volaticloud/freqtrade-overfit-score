"""Measure how much of a Freqtrade backtest survives out-of-sample.

    from freqtrade_overfit import load_summary, compute_overfit_score

    is_leg  = load_summary("backtest-result-in-sample.json")
    oos_leg = load_summary("backtest-result-out-of-sample.json")
    result  = compute_overfit_score(is_leg, oos_leg)

    print(result.score, result.band)
    for f in result.factors:
        print(" -", f.label)

The score is advisory. It does not tell you a strategy is good; it tells you how
much of the in-sample result held up, and whether the sample supports the claim.
"""

from .freqtrade import FreqtradeResultError, load_summary, strategy_names, summary_from_export
from .score import (
    BacktestSummary,
    OverfitBand,
    OverfitFactor,
    OverfitResult,
    compute_overfit_score,
    compute_walk_forward_score,
)
from .split import SplitPlan, plan_split, plan_walk_forward

__version__ = "0.1.0"

__all__ = [
    "BacktestSummary",
    "FreqtradeResultError",
    "OverfitBand",
    "OverfitFactor",
    "OverfitResult",
    "SplitPlan",
    "compute_overfit_score",
    "compute_walk_forward_score",
    "load_summary",
    "plan_split",
    "plan_walk_forward",
    "strategy_names",
    "summary_from_export",
]
