"""Read Freqtrade's own backtest output. No transformation step required.

Point these at the file ``freqtrade backtesting --export trades`` already wrote
(``user_data/backtest_results/backtest-result-*.json``) and you get a
:class:`~freqtrade_overfit.score.BacktestSummary` ready to score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .score import BacktestSummary

__all__ = ["summary_from_export", "load_summary", "strategy_names"]


class FreqtradeResultError(ValueError):
    """The file is not a Freqtrade backtest result we can read."""


def _strategy_block(result: Mapping[str, Any], strategy: Optional[str]) -> tuple[str, Mapping[str, Any]]:
    strategies = result.get("strategy")
    if not isinstance(strategies, Mapping) or not strategies:
        raise FreqtradeResultError(
            "no 'strategy' object in this file — is it a Freqtrade backtest result? "
            "Expected the output of `freqtrade backtesting --export trades`."
        )
    if strategy is not None:
        if strategy not in strategies:
            raise FreqtradeResultError(
                f"strategy {strategy!r} not in this result; found: {', '.join(sorted(strategies))}"
            )
        return strategy, strategies[strategy]
    if len(strategies) > 1:
        raise FreqtradeResultError(
            f"this result holds {len(strategies)} strategies ({', '.join(sorted(strategies))}); "
            "pass strategy=... to choose one"
        )
    name = next(iter(strategies))
    return name, strategies[name]


def _opt_float(block: Mapping[str, Any], *keys: str) -> Optional[float]:
    """First present, numeric, non-None key wins. Freqtrade has spelled the win
    rate both ``winrate`` and ``win_rate`` across versions."""
    for k in keys:
        if k in block and block[k] is not None:
            try:
                return float(block[k])
            except (TypeError, ValueError):
                continue
    return None


def summary_from_export(
    result: Mapping[str, Any],
    strategy: Optional[str] = None,
) -> BacktestSummary:
    """Build a summary from a parsed Freqtrade backtest result.

    ``strategy`` is required only when the file contains more than one.
    """
    _, block = _strategy_block(result, strategy)
    return BacktestSummary(
        total_trades=int(block.get("total_trades") or 0),
        profit_total=float(block.get("profit_total") or 0.0),
        sharpe=_opt_float(block, "sharpe"),
        profit_factor=_opt_float(block, "profit_factor"),
        win_rate=_opt_float(block, "winrate", "win_rate"),
    )


def load_summary(path: str | Path, strategy: Optional[str] = None) -> BacktestSummary:
    """Read a Freqtrade backtest result file and summarise it."""
    raw = Path(path).read_text()
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FreqtradeResultError(f"{path}: not valid JSON ({exc})") from exc
    return summary_from_export(result, strategy)


def strategy_names(path: str | Path) -> list[str]:
    """List the strategies present in a result file."""
    result = json.loads(Path(path).read_text())
    strategies = result.get("strategy")
    if not isinstance(strategies, Mapping):
        raise FreqtradeResultError(f"{path}: no 'strategy' object")
    return sorted(strategies)
