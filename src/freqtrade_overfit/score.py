"""Advisory overfit-risk scoring for backtests.

A backtest that looks great in-sample and falls apart out-of-sample is the most
common way a strategy fools its author. These pure functions turn that story
into a 0-100 score, a band, and human-readable factors explaining the number.

The score is ADVISORY. It never tells you a strategy is good or bad -- it tells
you how much of the in-sample result survived contact with unseen data, and how
much confidence the sample size supports.

Two shapes, scored on the same scale:

* :func:`compute_overfit_score` -- in-sample vs out-of-sample degradation.
* :func:`compute_walk_forward_score` -- consistency across N windows.

Nothing here does I/O or touches the network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Optional, Sequence

__all__ = [
    "OverfitBand",
    "OverfitFactor",
    "OverfitResult",
    "BacktestSummary",
    "compute_overfit_score",
    "compute_walk_forward_score",
]

# --- scoring constants -----------------------------------------------------
# Weights: how much each metric contributes to the degradation measure.
WEIGHT_SHARPE = 0.40
WEIGHT_PROFIT_TOTAL = 0.30
WEIGHT_PROFIT_FACTOR = 0.20
WEIGHT_WIN_RATE = 0.10

#: Out-of-sample trade count below which a result is treated as statistically
#: unreliable and the score is inflated toward 100.
MIN_RELIABLE_OOS_TRADES = 20
#: How hard a thin sample pushes the score up (0 = ignore, 1 = zero trades pins to 100).
LOW_TRADE_PENALTY_STRENGTH = 0.85
#: Coefficient of variation at/above which a walk-forward metric is maximally erratic.
CV_FULL_DISPERSION = 1.0
#: Per-metric IS->OOS degradation above which the metric is surfaced as a factor.
FACTOR_DEGRADATION_THRESHOLD = 0.10
#: Per-metric dispersion above which a walk-forward metric is surfaced as a factor.
WF_DISPERSION_FACTOR_THRESHOLD = 0.35
#: A strategy with no in-sample edge is floored here, so it can never show a
#: reassuring LOW band. See the honesty guard in both scorers.
UNPROFITABLE_BAND_FLOOR = 25.0


class OverfitBand(str, Enum):
    """Coarse risk classification derived from the 0-100 score."""

    LOW = "LOW"
    """Out-of-sample performance held up (score < 25)."""
    MODERATE = "MODERATE"
    """Some degradation, or limited confidence (25-60)."""
    HIGH = "HIGH"
    """Large degradation and/or too little data to trust (> 60)."""


@dataclass(frozen=True)
class OverfitFactor:
    """One human-readable reason contributing to the score.

    ``label`` is always populated -- the score is never a bare number.
    ``is_value`` / ``oos_value`` carry machine values for metric comparisons.
    """

    label: str
    is_value: Optional[float] = None
    oos_value: Optional[float] = None


@dataclass(frozen=True)
class OverfitResult:
    """The scored outcome. Always carries at least one factor."""

    score: int
    band: OverfitBand
    factors: list[OverfitFactor] = field(default_factory=list)


@dataclass
class BacktestSummary:
    """The metrics the score actually reads.

    Deliberately narrow. Build one with
    :func:`freqtrade_overfit.freqtrade.summary_from_export` rather than by hand
    when you have a Freqtrade result file.

    ``profit_total`` may be a ratio or a percentage -- the score only ever takes
    ratios between the two legs, so units cancel. Just be consistent.
    """

    total_trades: int = 0
    profit_total: float = 0.0
    sharpe: Optional[float] = None
    profit_factor: Optional[float] = None
    win_rate: Optional[float] = None


# --- numeric helpers -------------------------------------------------------


def _finite(v: float) -> bool:
    return not (math.isnan(v) or math.isinf(v))


def _deref(p: Optional[float]) -> float:
    """A missing metric reads as 0.0, matching the reference implementation."""
    return 0.0 if p is None else p


def _clamp01(v: float) -> float:
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def _clamp_score(v: float) -> float:
    if math.isnan(v) or v < 0:
        return 0.0
    return 100.0 if v > 100 else v


def _round_half_away_from_zero(v: float) -> int:
    """Round like Go's math.Round, NOT like Python's banker's-rounding round().

    Python rounds 0.5 to the nearest EVEN integer, so round(24.5) == 24 while
    Go gives 25 -- and 25 is a band boundary. Getting this wrong silently moves
    listings between LOW and MODERATE.
    """
    return int(math.floor(v + 0.5)) if v >= 0 else int(math.ceil(v - 0.5))


def _fmt(v: float) -> str:
    """Three significant digits, trailing zeros removed (Go's %.3g)."""
    return f"{v:.3g}"


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _stddev(vals: Sequence[float], mean: float) -> float:
    """POPULATION standard deviation (divide by N), matching the reference."""
    if not vals:
        return 0.0
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))


def _only_finite(vals: Iterable[float]) -> list[float]:
    return [v for v in vals if _finite(v)]


def _degradation(is_v: float, oos_v: float) -> tuple[float, bool]:
    """0..1 degradation for a higher-is-better metric.

    Returns ``ok=False`` for non-finite values or a non-positive in-sample
    baseline, where a degradation ratio is undefined.
    """
    if not _finite(is_v) or not _finite(oos_v):
        return 0.0, False
    if is_v <= 0:
        return 0.0, False
    return _clamp01((is_v - oos_v) / is_v), True


def _dispersion(vals: Sequence[float]) -> float:
    """Map window values to 0..1 erraticness via coefficient of variation."""
    mean = _mean(vals)
    sd = _stddev(vals, mean)
    eps = 1e-9
    if sd < eps:
        return 0.0  # perfectly flat across windows
    if abs(mean) < eps:
        return 1.0  # swings around zero -> maximally erratic
    return _clamp01((sd / abs(mean)) / CV_FULL_DISPERSION)


def _band_for_score(score: int) -> OverfitBand:
    if score < 25:
        return OverfitBand.LOW
    if score <= 60:
        return OverfitBand.MODERATE
    return OverfitBand.HIGH


def _finalize(score: float, factors: list[OverfitFactor], held_up_label: str) -> OverfitResult:
    rounded = _round_half_away_from_zero(_clamp_score(score))
    if not factors:
        factors = [OverfitFactor(label=held_up_label)]
    return OverfitResult(score=rounded, band=_band_for_score(rounded), factors=factors)


def _metric_factor(name: str, is_v: float, oos_v: float) -> OverfitFactor:
    return OverfitFactor(
        label=f"{name} {_fmt(is_v)}→{_fmt(oos_v)} OOS",
        is_value=is_v,
        oos_value=oos_v,
    )


def _unprofitable(s: Optional[BacktestSummary]) -> bool:
    """No genuine edge: a net loss, or a gross-losing profit factor.

    A low degradation score on such a run is misleading -- there is nothing to
    overfit -- so it must never be presented as low risk.
    """
    if s is None:
        return False
    if s.profit_total <= 0:
        return True
    return s.profit_factor is not None and _finite(s.profit_factor) and s.profit_factor < 1


def _apply_confidence(base: float, trades: int) -> float:
    confidence = _clamp01(trades / MIN_RELIABLE_OOS_TRADES)
    return base + (1 - confidence) * (100 - base) * LOW_TRADE_PENALTY_STRENGTH


# --- the two scorers -------------------------------------------------------


def compute_overfit_score(
    is_summary: Optional[BacktestSummary],
    oos_summary: Optional[BacktestSummary],
) -> OverfitResult:
    """Score in-sample vs out-of-sample degradation. Higher = more likely overfit.

    Guards non-positive in-sample baselines and non-finite metrics (both are
    excluded from the weighted sum) and penalises a thin out-of-sample sample.
    """
    if is_summary is None or oos_summary is None:
        return OverfitResult(
            score=100,
            band=OverfitBand.HIGH,
            factors=[OverfitFactor(label="insufficient data to assess overfit")],
        )

    metrics = [
        ("Sharpe", WEIGHT_SHARPE, _deref(is_summary.sharpe), _deref(oos_summary.sharpe),
         is_summary.sharpe is not None and oos_summary.sharpe is not None),
        ("Total return", WEIGHT_PROFIT_TOTAL, is_summary.profit_total, oos_summary.profit_total, True),
        ("Profit factor", WEIGHT_PROFIT_FACTOR, _deref(is_summary.profit_factor), _deref(oos_summary.profit_factor),
         is_summary.profit_factor is not None and oos_summary.profit_factor is not None),
        ("Win rate", WEIGHT_WIN_RATE, _deref(is_summary.win_rate), _deref(oos_summary.win_rate),
         is_summary.win_rate is not None and oos_summary.win_rate is not None),
    ]

    weighted_deg = 0.0
    total_weight = 0.0
    factors: list[OverfitFactor] = []
    for name, weight, is_v, oos_v, ok in metrics:
        if not ok:
            continue
        d, usable = _degradation(is_v, oos_v)
        if not usable:
            continue
        weighted_deg += weight * d
        total_weight += weight
        if d >= FACTOR_DEGRADATION_THRESHOLD:
            factors.append(_metric_factor(name, is_v, oos_v))

    if total_weight > 0:
        base = (weighted_deg / total_weight) * 100
    else:
        base = 100.0
        factors.append(OverfitFactor(label="in-sample metrics unusable — cannot assess degradation"))

    score = _apply_confidence(base, oos_summary.total_trades)
    if oos_summary.total_trades < MIN_RELIABLE_OOS_TRADES:
        factors.append(
            OverfitFactor(
                label=f"only {oos_summary.total_trades} OOS trades",
                oos_value=float(oos_summary.total_trades),
            )
        )

    held_up = "out-of-sample performance held up"
    if _unprofitable(is_summary):
        score = max(score, UNPROFITABLE_BAND_FLOOR)
        factors.append(
            OverfitFactor(
                label="in-sample strategy was unprofitable — overfit risk is not a meaningful signal"
            )
        )
        held_up = "in-sample strategy was unprofitable"
    return _finalize(score, factors, held_up)


def compute_walk_forward_score(windows: Sequence[Optional[BacktestSummary]]) -> OverfitResult:
    """Score consistency across N walk-forward windows of the SAME strategy.

    This is *validation* walk-forward -- no re-optimisation between windows.
    High dispersion of per-window metrics gives a high score. A thin window
    inflates the score through the same confidence penalty.
    """
    ws = [w for w in windows if w is not None]
    if len(ws) < 2:
        return OverfitResult(
            score=100,
            band=OverfitBand.HIGH,
            factors=[OverfitFactor(label="insufficient walk-forward windows to assess")],
        )

    def collect(get: Callable[[BacktestSummary], Optional[float]]) -> list[float]:
        # A missing metric becomes NaN and is dropped by _only_finite, matching
        # the reference implementation's collectPtr/onlyFinite pair.
        return [(math.nan if get(w) is None else float(get(w))) for w in ws]  # type: ignore[arg-type]

    metrics = [
        ("Sharpe", WEIGHT_SHARPE, collect(lambda s: s.sharpe)),
        ("Total return", WEIGHT_PROFIT_TOTAL, collect(lambda s: s.profit_total)),
        ("Profit factor", WEIGHT_PROFIT_FACTOR, collect(lambda s: s.profit_factor)),
        ("Win rate", WEIGHT_WIN_RATE, collect(lambda s: s.win_rate)),
    ]

    weighted_disp = 0.0
    total_weight = 0.0
    factors: list[OverfitFactor] = []
    for name, weight, raw in metrics:
        vals = _only_finite(raw)
        if len(vals) < 2:
            continue
        disp = _dispersion(vals)
        weighted_disp += weight * disp
        total_weight += weight
        if disp >= WF_DISPERSION_FACTOR_THRESHOLD:
            lo, hi = min(vals), max(vals)
            factors.append(
                OverfitFactor(
                    label=f"{name} ranged {_fmt(lo)}–{_fmt(hi)} across windows",
                    is_value=lo,
                    oos_value=hi,
                )
            )

    if total_weight > 0:
        base = (weighted_disp / total_weight) * 100
    else:
        base = 100.0
        factors.append(OverfitFactor(label="per-window metrics unusable — cannot assess consistency"))

    # Confidence keys on the THINNEST window: one under-traded window makes the
    # whole set unreliable.
    min_trades = min(w.total_trades for w in ws)
    score = _apply_confidence(base, min_trades)
    if min_trades < MIN_RELIABLE_OOS_TRADES:
        factors.append(
            OverfitFactor(
                label=f"only {min_trades} trades in the thinnest window",
                oos_value=float(min_trades),
            )
        )

    held_up = f"performance consistent across {len(ws)} windows"
    if _mean([w.profit_total for w in ws]) <= 0:
        score = max(score, UNPROFITABLE_BAND_FLOOR)
        factors.append(
            OverfitFactor(
                label="strategy was unprofitable across the windows — consistency is not a meaningful signal"
            )
        )
        held_up = "strategy was unprofitable across the windows"
    return _finalize(score, factors, held_up)
