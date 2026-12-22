# Reward Against Equal Weight and a Fully Invested Agent (RQ1)

Date: 2026-12-22 (arms fixed and submitted 2026-12-18)
Status: **done, validation years 2016–2022 only.** The locked design and its test-year and holdout results are unchanged. These arms are checks made after both, not a new selection.
Run: BistKA jobs `5004` (training), `5098` (ensembles), `5099` (analysis) and `5100` (controls); [HPC record](../hpc/hpc_sync_status.md). Config `config/pit_relative_reward_cashcap.yaml`; pool `slurm/pools/bistka_20261218.tasks`.

## Summary

- **Question:** the locked design trails equal weight. Can two small changes close the gap? One rewards the agent for beating equal weight instead of for its own return. The other removes its option to hold cash. Three arms: each change alone, and both.
- **Staying fully invested helps.** Against the locked design it raises the Sharpe ratio by +0.034 (+0.014 to +0.056) for single models and +0.052 (+0.026 to +0.076) for ensembles. Both gains survive a correction for the six comparisons (Holm).
- **It reaches equal weight but does not clearly beat it.** The fully invested ensemble made 5.9% a year against 5.6%, a Sharpe difference of +0.020 (−0.007 to +0.054). Every PPO ensemble of [job 4732](hyperparameter_sensitivity_20261203.md) trailed equal weight; this one is ahead, but not significantly. A single fully invested model still trails it: −0.033 (−0.070 to −0.006).
- **The reward against equal weight does not clearly help.** Alone it adds +0.024 for single models and +0.017 for ensembles, with intervals that include zero. It did not lower the cash share, and its seeds differ more. Added to the fully invested agent, it gives a lower Sharpe ratio (0.38 against 0.40 for ensembles), not a higher one.
- **The small lead is not a side effect of the schedule or of one seed.** Equal weight on the agent's own weekly schedule and trade band does no better than monthly equal weight. Whichever seed is left out, the ensemble's mean yearly lead stays above zero, but it falls from +0.32 points to between +0.01 and +0.26.
- **What this means for RQ1:** the best agent here is the one that stays closest to equal weight. The gain comes with less cash and smaller tilts, so it is not evidence of better stock picking.

## The arms

| Arm | `reward.benchmark` | `max_cash_weight` |
| --- | --- | ---: |
| Locked design (`pit_cashcap_hp_locked`, job 4732) | none | 20% |
| Reward against equal weight (`pit_cashcap_rel_ew`) | `equal_weight` | 20% |
| Fully invested (`pit_cashcap_full`) | none | 0% |
| Both changes (`pit_cashcap_rel_ew_full`) | `equal_weight` | 0% |

- **Reward against equal weight:** the log return, the differential Sharpe ratio and the new drawdown are computed on the return relative to an equal-weight portfolio of the tradable members. The weights of the three terms are the locked ones.
- **Fully invested:** the idea came from the holdout, where the locked agent held cash in 2026. So this arm is informed by data the design was not supposed to learn from, although no holdout data is used here.
- **Everything else is the locked design:** inputs, network, PPO settings, 100,000 steps, seeds 42–46, costs of 0.20% a side, and the ensemble with the 0.5-point band. `tests/test_pit_relative_reward_config.py` checks this.
- **Designs counted:** the three arms are designs 49–51 in the deflated Sharpe ratio.

## Results (validation years 2016–2022, 100k timesteps, 5 seeds, 0.20% cost per side)

| Policy | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean a year | Chained | Sharpe | Deflated Sharpe (51) | Mean max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fully invested, ensemble + band | 21.6% | 16.6% | −9.2% | 7.8% | −7.9% | 11.5% | 0.8% | 5.9% | 1.437 | 0.40 | 0.11 | −12.4% |
| Both changes, ensemble + band | 22.4% | 17.1% | −10.7% | 7.5% | −8.1% | 11.1% | −0.1% | 5.6% | 1.403 | 0.38 | 0.10 | −12.7% |
| Reward against equal weight, ensemble + band | 19.6% | 16.1% | −9.3% | 8.8% | −9.6% | 10.7% | 0.1% | 5.2% | 1.375 | 0.37 | 0.10 | −12.4% |
| Locked design (BistKA), ensemble + band | 19.9% | 16.3% | −9.8% | 7.0% | −9.4% | 9.8% | 0.7% | 4.9% | 1.347 | 0.35 | 0.09 | −12.4% |
| Fully invested, single models | 20.6% | 16.0% | −10.7% | 6.8% | −8.1% | 10.8% | −0.3% | 5.0% | 1.355 | 0.35 | 0.09 | −12.9% |
| Reward against equal weight, single models | 18.9% | 14.8% | −9.8% | 7.9% | −8.7% | 10.1% | −0.4% | 4.7% | 1.332 | 0.34 | 0.08 | −12.6% |
| Both changes, single models | 20.8% | 16.5% | −11.3% | 6.9% | −8.2% | 10.2% | −0.8% | 4.9% | 1.339 | 0.34 | 0.08 | −13.0% |
| Locked design (BistKA), single models | 19.0% | 14.7% | −10.3% | 6.0% | −8.6% | 9.4% | −0.3% | 4.3% | 1.295 | 0.31 | 0.07 | −12.6% |
| Equal weight, monthly | 22.2% | 16.5% | −10.0% | 6.5% | −8.5% | 11.9% | 0.7% | 5.6% | 1.407 | 0.38 | 0.10 | −12.7% |
| Control: equal weight, weekly + band | 22.5% | 16.7% | −9.4% | 7.0% | −9.0% | 10.9% | 0.4% | 5.6% | 1.405 | 0.38 | 0.10 | −12.6% |
| Control: equal weight, weekly, no band | 21.1% | 16.0% | −10.1% | 7.0% | −8.1% | 10.7% | 0.0% | 5.2% | 1.374 | 0.36 | 0.09 | −12.9% |
| SET50 ETF, buy and hold | 24.5% | 18.2% | −6.5% | 5.7% | −11.8% | 12.1% | 7.8% | 7.1% | 1.549 | 0.50 | 0.16 | −11.2% |

"Chained" is the value of 1 baht over the seven years (for single models, the mean of the five seeds). Rows are sorted by Sharpe ratio within each group.

![Ensembles against monthly equal weight, validation years 2016–2022](figures/pit_relative_reward_vs_equal_weight_20261222.png)

Sharpe difference with its 95% interval; bold where the interval excludes zero:

| Change | Single models vs locked | Ensembles vs locked | Single models vs equal weight | Ensembles vs equal weight | Ensembles vs equal weight, weekly + band |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fully invested | **+0.034** (+0.014 to +0.056) | **+0.052** (+0.026 to +0.076) | **−0.033** (−0.070 to −0.006) | +0.020 (−0.007 to +0.054) | +0.019 (−0.008 to +0.047) |
| Reward against equal weight | +0.024 (−0.002 to +0.057) | +0.017 (−0.013 to +0.049) | **−0.043** (−0.083 to −0.009) | −0.015 (−0.050 to +0.029) | −0.016 (−0.045 to +0.019) |
| Both changes | +0.023 (−0.014 to +0.056) | +0.030 (−0.013 to +0.064) | **−0.044** (−0.097 to −0.007) | −0.001 (−0.037 to +0.030) | −0.002 (−0.039 to +0.025) |
| Locked design |  |  | **−0.067** (−0.112 to −0.032) | −0.032 (−0.064 to +0.006) | **−0.032** (−0.064 to −0.000) |

## How the arms differ

Single models, mean of 35 (7 years × 5 seeds):

| Arm | Cash | Turnover a year after entry | Cost a year | Return before costs | Distance from equal weight | Spread across seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Locked design | 4.6% | 3.49× | 0.93 pts | 5.23% | 7.6% | 0.99 pts |
| Reward against equal weight | 4.7% | 3.15× | 0.87 pts | 5.58% | 8.0% | 1.40 pts |
| Fully invested | 0.2% | 3.57× | 0.97 pts | 5.99% | 4.3% | 0.45 pts |
| Both changes | 0.2% | 4.97× | 1.25 pts | 6.13% | 7.4% | 0.85 pts |

- **Costs are the gap.** Before costs a fully invested model earns 5.99%, about what monthly equal weight does (6.01%). But it pays 0.97 points in costs against 0.40, so it trails. Averaging five seeds and skipping small trades cuts the cost to 0.38 points, and the ensemble ends ahead.
- **The reward against equal weight did not remove cash.** Five of its 35 models held more than 15% cash on average, against four of the locked design's 35.
- **Why that reward changes little:** its main term is the log return minus equal weight's log return, and equal weight's return does not depend on what the agent does. So that term ranks the agent's choices exactly as before. Only the smaller Sharpe-ratio and drawdown terms change what is rewarded.

## Two checks on the fully invested ensemble

**Schedule control** (`scripts/pit_schedule_controls.py`). The agent trades weekly with a 0.5-point band; the benchmark trades monthly without one. Equal weight on the agent's schedule has a Sharpe ratio of 0.381, against 0.380 monthly. The ensemble leads this control by +0.019 (−0.008 to +0.047), as it leads the monthly benchmark.

**Leave one seed out.** Yearly return ahead of monthly equal weight, in points (annualized log returns):

| Fully invested ensemble | Median year (decision-7) | Mean year | Years ahead of 7 |
| --- | ---: | ---: | ---: |
| All five seeds | +0.11 | +0.32 | 5 |
| Without seed 42 | +0.22 | +0.24 | 4 |
| Without seed 43 | +0.11 | +0.01 | 4 |
| Without seed 44 | +0.28 | +0.08 | 4 |
| Without seed 45 | +0.10 | +0.15 | 4 |
| Without seed 46 | −0.03 | +0.26 | 3 |

No single seed carries the lead, unlike the A2C ensemble of [job 4732](hyperparameter_sensitivity_20261203.md), whose score fell from +0.41 to −0.73 without seed 42. The ensemble with both changes is weaker: its median is +0.22 but its mean is −0.04, and every version with a seed left out has a negative mean.

## Decision-7 scores

Median over the seven years of the yearly log return ahead of monthly equal weight (`config/relative_reward_candidates_20261218.yaml`):

| Candidate | Score (points a year) | Years ahead of 7 |
| --- | ---: | ---: |
| Both changes, ensemble | +0.22 | 4 |
| Fully invested, ensemble | +0.11 | 5 |
| Equal weight, monthly | 0 | |
| Locked design, ensemble | −0.21 | 2 |
| Reward against equal weight, ensemble | −0.58 | 2 |
| Fully invested, single models | −0.80 | 2 |
| Locked design, single models | −1.05 | 0 |
| Reward against equal weight, single models | −1.11 | 2 |
| Both changes, single models | −1.18 | 2 |

The two fully invested ensembles are the first PPO designs above zero. The rule's order between them is not reliable: the one it ranks first has the lower mean, Sharpe ratio and number of years ahead.

## Limits

- **Nothing here can be confirmed on unseen data.** The test years and the holdout were each used once, for the locked design.
- **51 designs have now been tried on these seven years.** The fully invested ensemble's deflated Sharpe ratio is 0.11, against 0.10 for equal weight.
- **The SET50 ETF is still ahead** at 7.1% a year, though not significantly.

## Compute

| Job | Work | Time | Outcome |
| --- | --- | ---: | --- |
| `5004` | 105 models, 32 CPUs | 9 h 56 min | 105 of 105 finished |
| `5005` | ensembles | 4 s | failed: the script did not wait for its own evaluations; fixed in `ffdc6a5` |
| `5006` | analysis | – | cancelled, because it depended on `5005` |
| `5098` | ensembles, 4 CPUs | 1 min 15 s | finished; replays match to 2.2 × 10⁻¹⁶ |
| `5099` | analysis, 4 CPUs | 4 min 2 s | finished |
| `5100` | controls and leave-one-seed-out, 8 CPUs | 3 min 10 s | finished |

Together about 358 SHr, nearly all of it job `5004`; about 4,458 SHr are left. A model took 2.6–3.0 hours with 32 running at once. Every file copied to the Mac matched BistKA's SHA-256. The locked ensemble rebuilt on BistKA matches the one evaluated on the Mac on 2026-12-03 to within 1.9 × 10⁻⁹.

A trial on Google Colab passed its smoke test but was lost when the runtime ended, so no result here comes from Colab.

## Files

In `~/drl_runs/` on the Mac and `results/` on BistKA:

- `pit_relative_reward_cashcap_bistka_20261218/`: the 105 models and their curves
- `pit_rel_ew_ensemble_20261218/`, `pit_full_ensemble_20261218/`, `pit_rel_ew_full_ensemble_20261218/`, `pit_hp_locked_ensemble_bistka_20261218/`
- `pit_walk_forward_combined_relative_reward_20261218/`: tables, tests, diagnostics and `decision7/`
- `pit_schedule_controls_20261222/`, `pit_relative_reward_leave_one_seed_20261222/`, `pit_walk_forward_combined_relative_reward_checks_20261222/`

## Commands

On BistKA, from the project folder:

```bash
sbatch --mem=48G --time=1-00:00:00 --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261218.tasks slurm/walk_forward_pool.sbatch
sbatch --dependency=afterok:<training job> --export=ALL,PROJECT_DIR=$PWD,ENSEMBLES=slurm/pools/ensembles_20261218.txt slurm/pit_ensemble_eval.sbatch
sbatch --dependency=afterok:<ensemble job> --export=ALL,PROJECT_DIR=$PWD slurm/pit_relative_reward_analysis.sbatch
sbatch --dependency=afterok:<analysis job> --export=ALL,PROJECT_DIR=$PWD slurm/pit_relative_reward_checks.sbatch
```
