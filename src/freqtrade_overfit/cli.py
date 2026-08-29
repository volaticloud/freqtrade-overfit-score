"""Command line interface.

    freqtrade-overfit score IS.json OOS.json
    freqtrade-overfit walk-forward w1.json w2.json w3.json
    freqtrade-overfit plan 20250101 20260101 --strategy MyStrat
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .freqtrade import FreqtradeResultError, load_summary
from .score import OverfitBand, OverfitResult, compute_overfit_score, compute_walk_forward_score
from .split import plan_split, plan_walk_forward

_BANDS = {OverfitBand.LOW: "LOW", OverfitBand.MODERATE: "MODERATE", OverfitBand.HIGH: "HIGH"}


_FOOTERS = {
    "split": "Higher means more of the in-sample result failed to survive out-of-sample.",
    "walk-forward": "Higher means the strategy performed less consistently across the windows.",
}


def _render(result: OverfitResult, as_json: bool, mode: str = "split") -> str:
    if as_json:
        return json.dumps(
            {
                "score": result.score,
                "band": result.band.value,
                "factors": [
                    {"label": f.label, "isValue": f.is_value, "oosValue": f.oos_value}
                    for f in result.factors
                ],
            },
            indent=2,
        )
    lines = [f"Overfit risk: {result.score}/100  ({_BANDS[result.band]})", ""]
    lines += [f"  · {f.label}" for f in result.factors]
    lines += ["", _FOOTERS[mode]]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="freqtrade-overfit",
        description="Measure how much of a Freqtrade backtest survives out-of-sample.",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="score an in-sample / out-of-sample pair")
    p_score.add_argument("in_sample", help="Freqtrade backtest result for the IS leg")
    p_score.add_argument("out_of_sample", help="Freqtrade backtest result for the OOS leg")
    p_score.add_argument("--strategy", help="strategy name, if the files hold more than one")

    p_wf = sub.add_parser("walk-forward", help="score consistency across N windows")
    p_wf.add_argument("windows", nargs="+", help="one Freqtrade backtest result per window")
    p_wf.add_argument("--strategy", help="strategy name, if the files hold more than one")

    p_plan = sub.add_parser("plan", help="plan a split and print the commands to run")
    p_plan.add_argument("start", help="YYYYMMDD or YYYY-MM-DD")
    p_plan.add_argument("end", help="YYYYMMDD or YYYY-MM-DD")
    p_plan.add_argument("--split-percent", type=int, default=20, help="OOS share, 5-50 (default 20)")
    p_plan.add_argument("--strategy", default="YourStrategy")
    p_plan.add_argument("--config", default="config.json")
    p_plan.add_argument("--walk-forward", type=int, metavar="N", help="plan N windows instead")

    args = parser.parse_args(argv)

    try:
        if args.cmd == "score":
            result = compute_overfit_score(
                load_summary(args.in_sample, args.strategy),
                load_summary(args.out_of_sample, args.strategy),
            )
            print(_render(result, args.json))
            return 0

        if args.cmd == "walk-forward":
            result = compute_walk_forward_score(
                [load_summary(w, args.strategy) for w in args.windows]
            )
            print(_render(result, args.json, "walk-forward"))
            return 0

        if args.cmd == "plan":
            if args.walk_forward:
                wins = plan_walk_forward(args.start, args.end, args.walk_forward)
                if args.json:
                    print(json.dumps([[a.isoformat(), b.isoformat()] for a, b in wins], indent=2))
                else:
                    print(f"{len(wins)} validation windows (same strategy, no re-optimisation):\n")
                    for i, (a, b) in enumerate(wins, 1):
                        print(f"  {i}. {a:%Y%m%d}-{b:%Y%m%d}   ({(b - a).days} days)")
                return 0
            plan = plan_split(args.start, args.end, args.split_percent)
            if args.json:
                print(json.dumps({
                    "inSample": [d.isoformat() for d in plan.in_sample],
                    "outOfSample": [d.isoformat() for d in plan.out_of_sample],
                    "splitPercent": plan.split_percent,
                }, indent=2))
            else:
                print(f"In-sample     {plan.timerange('in_sample')}   ({plan.in_sample_days} days)")
                print(f"Out-of-sample {plan.timerange('out_of_sample')}   ({plan.out_of_sample_days} days)")
                print()
                for line in plan.commands(args.strategy, args.config):
                    print(line)
            return 0
    except (FreqtradeResultError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
