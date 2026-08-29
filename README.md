# freqtrade-overfit-score

Measure how much of a Freqtrade backtest actually survives out-of-sample.

A strategy that looks brilliant in backtest and dies in live trading usually
didn't fail — it was never good. It was fitted to the period it was tested on.
This tool puts a number on how much of the in-sample result held up, and tells
you *which metrics* fell over.

It reads Freqtrade's own backtest output. No conversion step.

```console
$ freqtrade-overfit score backtest-result-IS.json backtest-result-OOS.json
Overfit risk: 43/100  (MODERATE)

  · Sharpe 2.44→1.55 OOS
  · Total return 2.34→0.28 OOS
  · Profit factor 1.61→1.44 OOS

Higher means more of the in-sample result failed to survive out-of-sample.
```

## Install

```bash
pip install freqtrade-overfit-score
```

No dependencies. Python 3.9+.

Until the first release lands on PyPI, install from source:

```bash
pip install git+https://github.com/volaticloud/freqtrade-overfit-score
```

## The part most people get wrong

The score needs two backtests, and producing them correctly matters more than
the number. `plan` works out the dates and prints the commands in order:

```console
$ freqtrade-overfit plan 20250101 20260101 --strategy MyStrategy
In-sample     20250101-20251020   (292 days)
Out-of-sample 20251020-20260101   (73 days)

# 1. optimise on the IN-SAMPLE leg only
freqtrade hyperopt --config config.json --strategy MyStrategy --timerange 20250101-20251020 --spaces buy sell roi stoploss
# 2. re-run the in-sample leg with the chosen parameters
freqtrade backtesting --config config.json --strategy MyStrategy --timerange 20250101-20251020 --export trades
# 3. run the OUT-OF-SAMPLE leg ONCE. Do not tune against this.
freqtrade backtesting --config config.json --strategy MyStrategy --timerange 20251020-20260101 --export trades
```

**Step 3 is the whole point.** Every time you look at the out-of-sample result
and go back to adjust parameters, you convert it into training data. Do that
twice and the score is decorative. If you need to iterate, split a *third*
period off and keep it sealed.

## Walk-forward

Consistency across several periods, same strategy, no re-optimisation between
them:

```bash
freqtrade-overfit plan 20250101 20260101 --walk-forward 3
freqtrade-overfit walk-forward w1.json w2.json w3.json
```

## As a library

```python
from freqtrade_overfit import load_summary, compute_overfit_score

result = compute_overfit_score(
    load_summary("backtest-result-IS.json"),
    load_summary("backtest-result-OOS.json"),
)
print(result.score, result.band)          # 43 OverfitBand.MODERATE
for factor in result.factors:
    print(factor.label)
```

## How the score works

Weighted degradation from in-sample to out-of-sample, then a confidence penalty
for thin samples.

| Metric | Weight |
|---|---:|
| Sharpe ratio | 0.40 |
| Total return | 0.30 |
| Profit factor | 0.20 |
| Win rate | 0.10 |

Per metric, degradation is `(IS - OOS) / IS`, clamped to 0–1. Metrics with a
non-positive in-sample baseline or a non-finite value are excluded rather than
guessed at. The weighted average across usable metrics becomes the base score.

Then **sample size**: fewer than 20 out-of-sample trades pushes the score toward
100, in proportion to how thin it is. Twelve trades that held up is not evidence
that anything held up.

| Score | Band | Reading |
|---|---|---|
| < 25 | LOW | Out-of-sample broadly held up |
| 25–60 | MODERATE | Real degradation, or limited confidence |
| > 60 | HIGH | Large degradation and/or too little data to trust |

**One honesty guard.** If the in-sample run wasn't profitable to begin with, the
score is floored at 25 and says so. A losing strategy that loses just as
consistently out-of-sample would otherwise score a reassuring LOW — there was
nothing to overfit. That is not a passing grade.

For walk-forward, dispersion replaces degradation: the coefficient of variation
of each metric across windows, saturating at 1.0. The confidence penalty keys on
the *thinnest* window.

## What this is not

It is not a quality score, and a low number is not permission to go live. It
answers one narrow question — how much of the in-sample result survived unseen
data — and it is advisory. Backtests remain a poor guide to the future for many
reasons this tool cannot see: look-ahead bias in your indicators, survivorship
bias in your pair list, slippage and fees that don't reflect real fills, and a
market regime that simply doesn't repeat.

Trading involves risk of loss. Nothing here is financial advice.

## Accuracy

The same algorithm runs in Go inside [VolatiCloud](https://volaticloud.com),
where it scores public marketplace strategies. Both implementations are pinned to
the same golden vectors in `tests/testdata/overfit_vectors.json`, so a score from
this package matches the platform's for identical inputs. If you find a case
where they disagree, that's a bug worth reporting.

## Releasing

Publishing uses PyPI Trusted Publishing, so no API token is stored in this repo.
Bump `version` in `pyproject.toml`, tag it, and cut a GitHub Release — the
workflow refuses a tag that disagrees with `pyproject.toml`, and runs the golden
vectors before it builds.

## Contributing

Issues and PRs welcome. If you're changing scoring behaviour, the golden vectors
change too — and they're a shared contract with the Go implementation, so say so
explicitly in the PR.

## About

Built and maintained by [VolatiCloud](https://volaticloud.com), a managed
Freqtrade platform. We run this scorer across a lot of strategies and thought the
measurement was more useful shared than kept.

Self-hosting Freqtrade is great, and this tool is for you whether or not you ever
use anything of ours. It makes no network calls and collects nothing.

**Not affiliated with or endorsed by the Freqtrade project.** Freqtrade is an
independent open-source project; this is a third-party tool that reads its
output.

## License

MIT — see [LICENSE](LICENSE).
