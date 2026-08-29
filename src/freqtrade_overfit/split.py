"""Plan an honest in-sample / out-of-sample split.

The scorer needs two backtests. Producing them correctly is where most people
go wrong, so this plans the split and prints the exact commands to run.

**The rule that makes the number mean anything:** optimise on the in-sample leg
only, then run the out-of-sample leg once with the parameters you chose and do
not touch it again. Every time you tune against the OOS leg you convert it into
training data and the score becomes decorative.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

__all__ = ["SplitPlan", "plan_split", "plan_walk_forward", "WALK_FORWARD_WINDOWS"]

#: Sequential out-of-sample validation windows. Three balances signal against
#: cost and keeps the resulting score interpretable.
WALK_FORWARD_WINDOWS = 3

_FMT = "%Y%m%d"


def _as_date(v: str | date | datetime) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    for fmt in (_FMT, "%Y-%m-%d"):
        try:
            return datetime.strptime(v, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unparseable date {v!r} — use YYYYMMDD or YYYY-MM-DD")


@dataclass(frozen=True)
class SplitPlan:
    """A planned split, with the commands that produce it."""

    in_sample: tuple[date, date]
    out_of_sample: tuple[date, date]
    split_percent: int

    @property
    def in_sample_days(self) -> int:
        return (self.in_sample[1] - self.in_sample[0]).days

    @property
    def out_of_sample_days(self) -> int:
        return (self.out_of_sample[1] - self.out_of_sample[0]).days

    def timerange(self, which: str = "in_sample") -> str:
        """A Freqtrade ``--timerange`` string for one leg."""
        lo, hi = self.in_sample if which == "in_sample" else self.out_of_sample
        return f"{lo.strftime(_FMT)}-{hi.strftime(_FMT)}"

    def commands(self, strategy: str, config: str = "config.json") -> list[str]:
        """The exact commands, in order. Run them in this order and no other."""
        return [
            f"# 1. optimise on the IN-SAMPLE leg only",
            f"freqtrade hyperopt --config {config} --strategy {strategy} "
            f"--timerange {self.timerange('in_sample')} --spaces buy sell roi stoploss",
            f"# 2. re-run the in-sample leg with the chosen parameters",
            f"freqtrade backtesting --config {config} --strategy {strategy} "
            f"--timerange {self.timerange('in_sample')} --export trades",
            f"# 3. run the OUT-OF-SAMPLE leg ONCE. Do not tune against this.",
            f"freqtrade backtesting --config {config} --strategy {strategy} "
            f"--timerange {self.timerange('out_of_sample')} --export trades",
        ]


def plan_split(
    start: str | date | datetime,
    end: str | date | datetime,
    split_percent: int = 20,
) -> SplitPlan:
    """Split ``[start, end]`` into a leading in-sample and trailing OOS period.

    ``split_percent`` is the share of the range given to out-of-sample, and must
    be 5-50: below 5 the OOS leg is too thin to mean anything, above 50 you are
    no longer training on the majority of your data.
    """
    if not 5 <= split_percent <= 50:
        raise ValueError(f"split_percent must be between 5 and 50, got {split_percent}")
    lo, hi = _as_date(start), _as_date(end)
    if hi <= lo:
        raise ValueError(f"end ({hi}) must be after start ({lo})")
    total = hi - lo
    boundary = lo + timedelta(days=int(total.days * (100 - split_percent) / 100))
    return SplitPlan(in_sample=(lo, boundary), out_of_sample=(boundary, hi), split_percent=split_percent)


def plan_walk_forward(
    start: str | date | datetime,
    end: str | date | datetime,
    windows: int = WALK_FORWARD_WINDOWS,
) -> list[tuple[date, date]]:
    """Partition ``[start, end]`` into equal contiguous validation windows.

    This is a *validation* walk-forward: the same strategy runs over each window
    with no re-optimisation between them, so each window is an independent
    sample and the score measures consistency across them. It is NOT an
    expanding-train or anchored optimisation walk-forward. Rounding remainder is
    absorbed into the final window so it ends exactly at ``end``.
    """
    if windows < 2:
        raise ValueError(f"need at least 2 windows to assess consistency, got {windows}")
    lo, hi = _as_date(start), _as_date(end)
    if hi <= lo:
        raise ValueError(f"end ({hi}) must be after start ({lo})")
    total = (hi - lo).days
    step = total // windows
    out: list[tuple[date, date]] = []
    for i in range(windows):
        ws = lo + timedelta(days=step * i)
        we = hi if i == windows - 1 else lo + timedelta(days=step * (i + 1))
        out.append((ws, we))
    return out
