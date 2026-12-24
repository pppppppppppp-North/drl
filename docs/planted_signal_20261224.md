# Can the Agent Find a Signal When There Is One? (RQ1)

Date: 2026-12-24 (arms and reading rule fixed 2026-12-23)
Status: **done, validation years 2016–2022 only.** A test of the method, not of a design. The locked design and its test-year and holdout results are unchanged, and the count of designs tried stays 55.
Run: BistKA jobs `5106` (training), `5107` (ensembles) and `5108` (analysis); [HPC record](../hpc/hpc_sync_status.md). [Plan with the reading rule](planted_signal_plan_20261223.md). Config `config/pit_planted_signal.yaml`; pool `slurm/pools/bistka_20261223.tasks`.

> **The planted signal contains future returns.** No return on this page is an achievable performance.

## Summary

- **Question:** the learned designs end up close to equal weight. Do the inputs hold too little, or can the agent not learn from them? The fully invested agent got one extra input that really predicts returns, by a known amount.
- **By the rule fixed before the run, no arm uses its signal.** The best arm uses 5.5% of what trading the signal directly would; the rule asked for 10%.
- **Strong signals were missed too.** At a strength of 0.20, about four times the [LSTM forecaster](pit_lstm_forecast_5seeds_20261202.md)'s, the monthly ensemble made 6.5% a year. Trading the signal directly made 17.8%, and equal weight 5.6%.
- **The agents found the direction, but barely acted on it.** All four arms with a signal of 0.20 or 0.40 leaned the right way in all seven years, by a tiny amount.
- **What this means for RQ1:** the near-equal weights come at least partly from the learning method. They are not evidence that these inputs hold no usable signal.
- **Next step, from the plan:** change how the agent learns before trying more data or more settings.

![Share of the planted signal that each arm uses](figures/pit_planted_signal_use_20261224.png)

## Main result: how much of the signal is used

"Tilt" is how much more of the signal a portfolio holds than an even split of the same stocks. Means of three seeds over seven years. An arm had to pass all three checks: above zero in every year, above the noise arm's largest yearly tilt (0.057), and at least 10% of the direct rule's tilt.

| Arm | Signal | Decides | Training | Tilt | Lowest year | Years above zero | Share of the direct rule | Uses the signal? |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `planted_000` | 0 (noise) | monthly | 80,000 decisions | −0.004 | −0.057 | 5 of 7 | −0.4% | (control) |
| `planted_005` | 0.05 | monthly | 80,000 decisions | 0.007 | −0.019 | 6 of 7 | 0.8% | no |
| `planted_010` | 0.10 | monthly | 80,000 decisions | 0.020 | −0.001 | 6 of 7 | 2.2% | no |
| `planted_020` | 0.20 | monthly | 80,000 decisions | 0.049 | 0.018 | 7 of 7 | 5.5% | no |
| `planted_040_20k` | 0.40 | monthly | 20,000 decisions | 0.033 | 0.002 | 7 of 7 | 3.8% | no |
| `planted_020_daily` | 0.20 | weekly | 100,000 daily steps | 0.019 | 0.001 | 7 of 7 | 2.0% | no |
| `planted_020_weekly_20k` | 0.20 | weekly | 20,000 decisions | 0.012 | 0.004 | 7 of 7 | 1.3% | no |

- **Not a close call.** Every arm misses the 10% line, whatever the noise arm's value.
- **Daily against decision steps:** with the same number of decisions, the two weekly arms use 2.0% and 1.3%. The idle samples of the old training did not hide the signal; neither training style picks it up.

## Returns (second measure)

Three-seed ensembles with the 0.5-point band. The Sharpe difference is against monthly equal weight, with its 95% interval and a Holm correction over the six arms with a signal.

| Arm | Agent, a year | Direct rule, a year | Share of the rule's lead | Sharpe difference | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.05, monthly | 5.9% | 7.5% | 16% | +0.021 (−0.012 to +0.066) | 0.32 |
| 0.10, monthly | 6.0% | 10.8% | 7% | +0.025 (−0.005 to +0.061) | 0.21 |
| 0.20, monthly | 6.5% | 17.8% | 7% | +0.054 (+0.017 to +0.113) | 0.009 |
| 0.40, monthly, short training | 6.2% | 33.0% | 2% | +0.029 (−0.002 to +0.070) | 0.18 |
| 0.20, weekly, daily steps | 5.4% | 14.8% | −2% | −0.007 (−0.037 to +0.024) | 0.68 |
| 0.20, weekly, decision steps | 5.8% | 14.8% | 2% | +0.015 (−0.016 to +0.046) | 0.32 |
| Noise only, monthly | 6.1% | 4.5% |  | +0.036 (+0.004 to +0.070) | (control) |
| Equal weight, monthly | 5.6% |  |  |  |  |

- **Only the monthly 0.20 arm is significantly ahead of equal weight.** It is not significantly ahead of the noise arm (+0.018, −0.014 to +0.070), so this lead cannot be put down to the signal.
- **The noise arm is ahead of equal weight as well,** by 0.5 points a year. So small shares of the rule's lead, such as the 16% at 0.05, are not evidence of use.

## Checks that this is not a fault in the test

- **The agent sees the signal.** Each model's record lists its planted input. The rule trades the signal from the same table the agent observes, and its tilt is 0.87–0.92, as designed.
- **The signal is there in training.** The 0.20 signal's correlation with the ranked returns of all stocks is 0.13–0.21 in each year from 2012 to 2022. The 0.05 signal is weak in the first training years (−0.01 to 0.06).
- **The training reward pays for using it.** On the training years of the 2016, 2019 and 2022 models, the direct rule earns more reward than equal weight at 0.20 and 0.40 every time. At 0.10 it does for 2019 and 2022. At 0.05 it is slightly ahead for 2019 and 2022 and clearly behind for 2016, so a careful agent could rightly ignore that one.
- **The agent can represent the rule.** Its scores may range from −5 to +5, and the rule only needs each stock's own signal as its score.
- **The analysis detects use.** Before the run, made-up agents that follow a signal by a known amount got the right verdicts.

## A likely reason (not tested)

- **The exploration noise swamps the scores.** Its standard deviation starts at 1 and is still 0.89–0.99 at the end. The holdings of the trained models imply scores that differ between stocks by about 0.06–0.20 at most.
- **One reward covers all stocks.** Each decision sets about 44 scores at once and gets a single number back, so little of it says which stock was a good choice.
- **Less noise alone was not enough** on the real inputs ([report](decision_steps_20261223.md)), but that arm had no planted signal, so it does not test this reason.

## What this changes in earlier conclusions

- **RQ1:** "the DRL agent does not beat equal weight" stands. "Because these inputs hold no usable signal" would not follow.
- **RQ2 and RQ3:** the comparisons of data sources used this kind of training. For inputs that differ between stocks, such as the sector, "no measurable gain" says little about the source, because the agent would probably have missed even a strong signal in it. Inputs that are the same for all stocks (policy rate, macro proxies, the ETF) act through cash, which this test does not cover.

## Limits

- **Up to 80,000 decisions.** The strongest signal had only 20,000. The tilt might keep growing with much longer training; that was not tested.
- **One method:** PPO with this network, the plan's reward and full investment. A2C, the 300,000-step runs and the cash-capped design were not tested.
- **Three seeds.** They differ: at 0.20 monthly, their mean tilts are 0.057, 0.018 and 0.073.
- **One clean input.** A real signal spread over several inputs is harder to find, not easier.
- **This does not show that the real inputs hold a usable signal,** only that this agent's results cannot rule one out.

## Next step

The plan's reading for this outcome is to change the learning method first. The most direct change is to train the stock scores on the returns themselves, stock by stock, as the LSTM forecaster does, and let the agent decide how far to lean on them and when to trade. It should pass this planted-signal test before it is run on the real inputs. It needs a new plan and a new go-ahead.

## Compute

| Job | Work | Time | Outcome |
| --- | --- | ---: | --- |
| `5106` | 147 models, 32 CPUs | 9 h 28 min | 147 of 147 finished |
| `5107` | ensembles, 8 CPUs | 55 s | finished; replays match to 2.2 × 10⁻¹⁶ |
| `5108` | analysis, 8 CPUs | 11 min 1 s | finished |

Together about 343 SHr; about 3,826 SHr are left. All 1,775 files copied to the Mac matched BistKA's SHA-256.

## Files

In `~/drl_runs/` on the Mac and `results/` on BistKA:

- `pit_planted_signal_bistka_20261223/`: the 147 models and their curves
- `pit_planted_<arm>_ensemble_20261223/`: one folder per arm
- `pit_planted_rules_20261223/`: the direct rules
- `pit_walk_forward_combined_planted_signal_20261223/`: signal use, verdicts, returns, tests and diagnostics
- `logs_planted_20261224/` (Mac only): the job logs

## Commands

The three `sbatch` commands are in the [plan](planted_signal_plan_20261223.md#commands). The figure, from the repository root:

```bash
python -m scripts.plot_planted_signal \
  --run-dir ../pit_walk_forward_combined_planted_signal_20261223 \
  --output docs/figures/pit_planted_signal_use_20261224.png
```
