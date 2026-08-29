"""Cross-implementation golden vectors.

This scorer exists twice: in Go inside VolatiCloud (which scores marketplace
listings) and here in Python (which scores everyone else's backtests). If the
two drift, someone runs this tool, gets one number, publishes to the
marketplace and sees another -- and the only asset this package has is being
trustworthy.

So behaviour is the contract, not code. ``testdata/overfit_vectors.json`` is
generated from the Go implementation and BOTH must satisfy it. A failure here
means the implementations disagree; fix the code, never the file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from freqtrade_overfit.score import (
    BacktestSummary,
    compute_overfit_score,
    compute_walk_forward_score,
)

VECTORS = json.loads((Path(__file__).parent / "testdata" / "overfit_vectors.json").read_text())


def _num(v):
    """Vectors encode non-finite values as strings Python's float() accepts."""
    if v is None:
        return None
    return float(v) if isinstance(v, str) else float(v)


def _summary(d):
    if d is None:
        return None
    return BacktestSummary(
        total_trades=d["totalTrades"],
        profit_total=d["profitTotal"],
        sharpe=_num(d.get("sharpe")),
        profit_factor=_num(d.get("profitFactor")),
        win_rate=_num(d.get("winRate")),
    )


def _run(case):
    if case["kind"] == "walkforward":
        return compute_walk_forward_score([_summary(w) for w in case.get("windows") or []])
    return compute_overfit_score(_summary(case.get("is")), _summary(case.get("oos")))


@pytest.mark.parametrize("case", VECTORS, ids=[c["name"] for c in VECTORS])
def test_matches_reference_implementation(case):
    got = _run(case)
    want = case["expected"]

    assert got.score == want["score"], (
        f"{case['name']}: score {got.score} != reference {want['score']} — "
        "the Go and Python implementations have drifted"
    )
    assert got.band.value == want["band"]
    assert [f.label for f in got.factors] == want["factors"]


def test_vector_file_covers_the_dangerous_branches():
    """A vector file that lost its edge cases would pass vacuously."""
    names = {c["name"] for c in VECTORS}
    for required in (
        "zero_oos_trades",
        "nil_is",
        "nil_oos",
        "non_finite_sharpe_excluded",
        "unprofitable_is_floors_band",
        "wf_single_window_insufficient",
    ):
        assert required in names, f"vector file lost the {required!r} case"
    assert len(VECTORS) >= 15


def test_banker_rounding_would_break_the_band_boundary():
    """Guards the specific trap: Python's round() is banker's rounding.

    round(24.5) == 24 in Python but Go's math.Round gives 25 — and 25 is the
    LOW/MODERATE boundary, so the wrong rounding silently reclassifies results.
    """
    from freqtrade_overfit.score import _round_half_away_from_zero

    assert _round_half_away_from_zero(24.5) == 25
    assert round(24.5) == 24  # what we must NOT do
    assert _round_half_away_from_zero(23.5) == 24
    assert _round_half_away_from_zero(-0.5) == -1


def test_population_not_sample_stddev():
    """Dispersion uses population stddev (÷N). Sample stddev (÷N-1) inflates it."""
    from freqtrade_overfit.score import _stddev

    vals = [1.0, 2.0, 3.0]
    assert _stddev(vals, 2.0) == pytest.approx(math.sqrt(2.0 / 3.0))
