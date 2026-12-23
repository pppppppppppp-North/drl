# Learning From Decisions Only, With Less Exploration Noise (RQ1)

Date: 2026-12-23 (arms and reading rule fixed 2026-12-22)
Status: **done, validation years 2016–2022 only.** The locked design and its test-year and holdout results are unchanged. These arms are checks made after both, not a new selection.
Run: BistKA jobs `5101` (training), `5102` (ensembles) and `5103` (analysis); [HPC record](../hpc/hpc_sync_status.md). [Plan with the reading rule](decision_steps_plan_20261222.md). Config `config/pit_decision_steps_full.yaml`; pool `slurm/pools/bistka_20261222.tasks`.

## Summary

- **Question:** the [fully invested agent](relative_reward_20261218.md) only draws level with equal weight. Is that because its training is noisy? Four of every five training samples were actions that did nothing, and the random exploration was large. Four arms remove these problems.
- **No arm improves on the reference.** Against the fully invested ensemble trained on daily steps, the Sharpe differences are −0.002 to −0.018, and every interval includes zero. By the rule fixed before the run, the training change is not an improvement.
- **No arm is clearly ahead of equal weight.** The best, 100,000 decisions, made 5.9% a year against 5.6%: +0.019 (−0.011 to +0.048). The other three ensembles are within 0.004 of equal weight.
- **The agents are close to equal weight itself.** Each new ensemble's returns follow equal weight on its own schedule to within 0.27–0.45% a year. Two versions of equal weight on different schedules differ by more than that (0.59–0.96%).
- **There is no sign of stock picking.** Before costs, single models earn 5.8–6.0% a year, against 6.0% for monthly equal weight.
- **What this means for RQ1:** cleaner training did not uncover a stock-picking signal in these inputs. The best use of the agent found so far is to stay fully invested, near equal weight, and trade little.

## The arms

All are fully invested and equal the reference except for what the table shows. Seeds 42–46, seven validation years, 0.20% cost per side.

| Arm | Training steps | Decides every | Starting noise | Noise at the end |
| --- | ---: | ---: | ---: | ---: |
| Reference: `pit_cashcap_full` (job 5004) | 100,000 sessions (20,000 decisions) | 5 sessions | 1 | 0.95 |
| 100k decisions: `pit_full_steps` | 100,000 decisions | 5 sessions | 1 | 0.88 |
| 100k decisions, less noise: `pit_full_steps_lownoise` | 100,000 decisions | 5 sessions | 0.37 | 0.35 |
| 20k decisions: `pit_full_steps_20k` | 20,000 decisions | 5 sessions | 1 | 0.98 |
| 20k monthly decisions: `pit_full_steps_monthly_20k` | 20,000 decisions | 21 sessions | 1 | 0.99 |

"Noise" is the standard deviation of the sampled stock scores, averaged over 35 models. The arms are designs 52–55 in the deflated Sharpe ratio.

## Results

| Policy | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean a year | Chained | Sharpe | Deflated Sharpe (55) | Mean max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference, ensemble + band | 21.6% | 16.6% | −9.2% | 7.8% | −7.9% | 11.5% | 0.8% | 5.9% | 1.437 | 0.40 | 0.11 | −12.4% |
| 100k decisions, ensemble + band | 22.7% | 16.3% | −9.3% | 7.5% | −7.4% | 10.8% | 0.4% | 5.9% | 1.434 | 0.40 | 0.11 | −12.5% |
| 100k decisions, less noise, ensemble + band | 21.8% | 16.6% | −9.3% | 7.3% | −8.6% | 10.8% | 0.7% | 5.6% | 1.409 | 0.38 | 0.10 | −12.5% |
| 20k monthly decisions, ensemble + band | 22.4% | 17.1% | −9.9% | 7.0% | −9.5% | 11.5% | 0.8% | 5.6% | 1.406 | 0.38 | 0.10 | −12.4% |
| 20k decisions, ensemble + band | 22.4% | 16.6% | −9.2% | 7.2% | −9.0% | 10.6% | 0.6% | 5.6% | 1.407 | 0.38 | 0.10 | −12.6% |
| 20k monthly decisions, single models | 22.1% | 16.6% | −10.0% | 6.6% | −8.6% | 11.8% | 0.8% | 5.6% | 1.406 | 0.38 | 0.10 | −12.7% |
| 20k decisions, single models | 20.9% | 16.1% | −10.1% | 6.9% | −8.1% | 10.9% | −0.1% | 5.2% | 1.374 | 0.36 | 0.09 | −12.9% |
| 100k decisions, less noise, single models | 21.0% | 16.0% | −10.2% | 6.8% | −8.2% | 10.2% | −0.1% | 5.1% | 1.360 | 0.35 | 0.08 | −12.9% |
| 100k decisions, single models | 21.2% | 16.1% | −10.3% | 6.9% | −8.0% | 10.4% | −0.7% | 5.1% | 1.360 | 0.35 | 0.08 | −13.0% |
| Reference, single models | 20.6% | 16.0% | −10.7% | 6.8% | −8.1% | 10.8% | −0.3% | 5.0% | 1.355 | 0.35 | 0.08 | −12.9% |
| Equal weight, monthly | 22.2% | 16.5% | −10.0% | 6.5% | −8.5% | 11.9% | 0.7% | 5.6% | 1.407 | 0.38 | 0.10 | −12.7% |
| Control: equal weight, monthly + band | 23.0% | 17.1% | −9.7% | 7.4% | −9.0% | 11.1% | 0.7% | 5.8% | 1.423 | 0.39 | 0.10 | −12.5% |
| Control: equal weight, weekly + band | 22.5% | 16.7% | −9.4% | 7.0% | −9.0% | 10.9% | 0.4% | 5.6% | 1.405 | 0.38 | 0.10 | −12.6% |
| Control: equal weight, weekly, no band | 21.1% | 16.0% | −10.1% | 7.0% | −8.1% | 10.7% | 0.0% | 5.2% | 1.374 | 0.36 | 0.09 | −12.9% |
| SET50 ETF, buy and hold | 24.5% | 18.2% | −6.5% | 5.7% | −11.8% | 12.1% | 7.8% | 7.1% | 1.549 | 0.50 | 0.16 | −11.2% |

"Chained" is the value of 1 baht over the seven years (for single models, the mean of the five seeds).

![Ensembles against monthly equal weight, validation years 2016–2022](figures/pit_decision_steps_vs_equal_weight_20261223.png)

Ensembles: Sharpe difference with its 95% interval. No interval excludes zero.

| Arm | Against the reference (main comparison) | Against equal weight, monthly | Against equal weight on its own schedule and band |
| --- | ---: | ---: | ---: |
| 100k decisions | −0.002 (−0.032 to +0.027) | +0.019 (−0.011 to +0.048) | +0.018 (−0.006 to +0.039) |
| 100k decisions, less noise | −0.016 (−0.041 to +0.007) | +0.004 (−0.023 to +0.035) | +0.003 (−0.012 to +0.019) |
| 20k decisions | −0.018 (−0.047 to +0.010) | +0.002 (−0.025 to +0.033) | +0.001 (−0.012 to +0.015) |
| 20k monthly decisions | −0.017 (−0.051 to +0.020) | +0.003 (−0.021 to +0.036) | −0.010 (−0.022 to +0.003) |
| Reference |  | +0.020 (−0.007 to +0.054) | +0.019 (−0.008 to +0.047) |

Holm-corrected one-sided p-values for the main comparison are all 1.

**Single models.** Only the monthly arm differs from the reference: +0.032 (+0.004 to +0.071), Holm p = 0.04 over the four arms. This was not the main comparison, and the schedule explains most of it: equal weight itself gains 0.021 when it trades monthly instead of weekly.

## Why cleaner training did not help

Mean of 35 single models, or of the seven yearly ensembles:

| Policy | Return before costs | Cost a year | Turnover a year after entry | Distance from an even split | Returns differ from equal weight on its schedule by |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference, single models | 5.99% | 0.97 pts | 3.57× | 4.3% |  |
| 100k decisions, single models | 5.95% | 0.88 pts | 3.20× | 4.0% |  |
| 100k decisions, less noise, single models | 5.78% | 0.72 pts | 2.43× | 2.6% |  |
| 20k decisions, single models | 5.83% | 0.61 pts | 1.90× | 2.1% |  |
| 20k monthly decisions, single models | 6.04% | 0.44 pts | 1.07× | 2.0% |  |
| Reference, ensemble + band | 6.27% | 0.38 pts | 0.77× | 4.6% | 0.66% a year |
| 100k decisions, ensemble + band | 6.21% | 0.34 pts | 0.61× | 4.6% | 0.45% a year |
| 100k decisions, less noise, ensemble + band | 5.93% | 0.33 pts | 0.54× | 4.5% | 0.39% a year |
| 20k decisions, ensemble + band | 5.93% | 0.32 pts | 0.51× | 4.5% | 0.32% a year |
| 20k monthly decisions, ensemble + band | 5.94% | 0.31 pts | 0.47× | 4.2% | 0.27% a year |
| Equal weight, monthly | 6.01% | 0.40 pts | 0.91× |  |  |

- **An untrained agent already starts near equal weight.** Its output layers begin close to zero, so the first allocations are nearly even (`SharedAssetPolicy._build`). Arms with fewer updates or less noise stay closer to that start.
- **Moving further away did not clearly pay.** The two ensembles that differ most from equal weight have the best returns, but neither lead is significant.
- **Most of an ensemble's distance from an even split is price drift.** With the trade band, equal weight with no model at all sits 4.1–4.3% away from one.
- **Single models match equal weight on their own schedule.** The 20k weekly models have a Sharpe ratio of 0.358, against 0.359 for weekly equal weight without a band. The monthly models have 0.380, the same as monthly equal weight.
- **The idle samples cost time more than quality.** With 20,000 decisions a model trains in about 0.6 hours instead of 3, and the results are not significantly different. But that arm is also close to plain equal weight, so this is not evidence that it learned as much.

## Decision-7 scores

Median over the seven years of the yearly log return ahead of monthly equal weight (`config/decision_steps_candidates_20261222.yaml`):

| Candidate | Score (points a year) | Mean year | Years ahead of 7 |
| --- | ---: | ---: | ---: |
| 100k decisions, ensemble | +0.44 | +0.29 | 4 |
| 20k monthly decisions, ensemble | +0.15 | −0.01 | 5 |
| Reference, ensemble | +0.11 | +0.32 | 5 |
| 20k decisions, ensemble | +0.05 | +0.01 | 4 |
| 20k monthly decisions, single models | +0.02 | −0.01 | 4 |
| 100k decisions, less noise, ensemble | +0.01 | +0.02 | 4 |
| Equal weight, monthly | 0 | 0 | |
| 100k decisions, single models | −0.40 | −0.51 | 2 |
| 20k decisions, single models | −0.40 | −0.35 | 2 |
| 100k decisions, less noise, single models | −0.51 | −0.50 | 2 |
| Reference, single models | −0.80 | −0.56 | 2 |

The 100k-decision ensemble has the highest score of any DRL design in this project, just above the A2C ensemble's +0.41. That does not make it better than the reference: its mean year, Sharpe ratio and number of years ahead are all slightly lower. It was not rebuilt with a seed left out, because the plan asks for that only when an arm is ahead.

## Limits

- **Small gains cannot be seen here.** The intervals are about ±0.03 wide, so a true lead below about 0.45 points a year would not show as significant.
- **Nothing here can be confirmed on unseen data.** The test years and the holdout were each used once, for the locked design.
- **55 designs have now been tried on these seven years.** The best new ensemble's deflated Sharpe ratio is 0.11, against 0.10 for equal weight.
- **This covers price inputs and PPO with this network.** It does not show that no method could pick these stocks.
- **The SET50 ETF is still ahead** at 7.1% a year, though not significantly.

## Compute

| Job | Work | Time | Outcome |
| --- | --- | ---: | --- |
| `5101` | 140 models, 32 CPUs | 8 h 0 min | 140 of 140 finished |
| `5102` | ensembles, 4 CPUs | 1 min 9 s | finished; replays match to 2.2 × 10⁻¹⁶ |
| `5103` | analysis, 8 CPUs | 4 min 56 s | finished |

Together about 289 SHr; about 4,169 SHr are left. A model with 100,000 steps took about 3 hours, and one with 20,000 about 0.6 hours. All 1,543 files copied to the Mac matched BistKA's SHA-256.

## Files

In `~/drl_runs/` on the Mac and `results/` on BistKA:

- `pit_decision_steps_full_bistka_20261222/`: the 140 models and their curves
- `pit_full_steps_ensemble_20261222/`, `pit_full_steps_lownoise_ensemble_20261222/`, `pit_full_steps_20k_ensemble_20261222/`, `pit_full_steps_monthly_20k_ensemble_20261222/`
- `pit_schedule_controls_steps_20261222/`: equal weight on the agents' schedules
- `pit_walk_forward_combined_decision_steps_20261222/`: tables, tests, diagnostics and `decision7/`
- `logs_steps_20261223/` (Mac only): the job logs and the SHA-256 list

## Commands

The three `sbatch` commands are in the [plan](decision_steps_plan_20261222.md#commands). The figure, from the repository root:

```bash
python -m scripts.plot_relative_to_reference \
  --chained ../pit_walk_forward_combined_decision_steps_20261222/walk_forward_chained_equity.csv \
  --series "pit_full_steps_ensemble_band=100k decisions" "pit_full_steps_lownoise_ensemble_band=100k decisions, less noise" \
    "pit_full_steps_20k_ensemble_band=20k decisions" "pit_full_steps_monthly_20k_ensemble_band=20k monthly decisions" \
  --controls "pit_cashcap_full_ensemble_band=Reference agent (daily steps)" "pit_equal_weight_weekly_band=Equal weight, weekly + band" \
  --title "Training on decisions only: ensembles against monthly equal weight, 2016–2022" \
  --output docs/figures/pit_decision_steps_vs_equal_weight_20261223.png
```
