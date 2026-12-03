# Hyperparameter Sensitivity of the Locked Point-in-Time Design (RQ1/RQ4/RQ6)

Date: 2026-12-03
Status: **done, validation years 2016–2022 only.** The locked design and its test-year and holdout results are unchanged; this is a check made after them, not a new selection.
Run: BistKA job `4732` (280 tasks, 2026-12-02 18:11 to 2026-12-03 17:53; [HPC record](../hpc/hpc_sync_status.md)). Config `config/pit_hyperparameter_cashcap.yaml` (commit `9c139c5`); pool `slurm/pools/bistka_20261202.tasks`.

## Summary

- **Question:** the locked design's training settings were SB3's PPO defaults (with 128 steps per rollout and minibatches of 64) and were never tuned. Do the negative results hold under other settings (RQ1)? Does A2C do as it did on five stocks (RQ4)? Can BistKA run a tuning sweep (RQ6)? Eight arms trained on BistKA: the locked design retrained there, and seven arms that each change one training setting. Everything else is fixed: inputs (11 technical + 5 ETF), shared LSTMs, shared-weight actor, sticky slots, the 20% cash cap, the plan reward, weekly decisions, 0.20% cost per side, 100k timesteps, seeds 42–46 and folds 2016–2022.
- **No setting lifts the design above equal weight.** Every PPO arm's ensemble with the band trails equal weight (Sharpe −0.006 to −0.037; significantly only for the entropy bonus). All eight single-model arms trail it, six of them significantly. The best arm, A2C, made 5.8% a year as an ensemble against 5.6% for equal weight. That is a Sharpe difference of +0.030 (−0.028 to +0.092), not significant.
- **Most settings change little.** Against the locked settings retrained in the same job, the PPO arms move the Sharpe ratio by −0.006 to +0.039. Two single-model gains have intervals above zero: 512 steps per rollout (+0.039, +0.021 to +0.060) and GAE lambda 0.99 (+0.028, +0.005 to +0.052). Corrected for the 14 comparisons (Holm), only the 512-step gain remains. That arm trades least (2.0× a year after entry against 3.5×) and stays closest to equal weight. Even so, its single models still trail equal weight significantly (−0.028).
- **The platform matters about as much as the settings.** The locked design retrained on BistKA is a little behind its own Mac run: −0.018 (−0.038 to +0.003) for single models and −0.009 for ensembles. Most of the setting changes are this small.
- **A2C is ahead of PPO, but not convincingly.** A2C beats the locked settings by +0.056 (−0.005 to +0.116) for single models and +0.061 (−0.002 to +0.119) for ensembles. Both intervals touch zero, and neither survives the correction. A2C trades more (5.5× a year after entry), tilts further from equal weight and spreads more across seeds (1.73 points against 0.99). It earns more before costs (6.5% against 5.2%), and that more than pays for the extra 0.46 points of cost. On five stocks at 100k, A2C had trailed PPO (−0.11, −0.26 to +0.04).
- **Decision-7 would now pick a DRL design, but on one model's year.** The A2C ensemble scores +0.41 points a year, ahead of equal weight in 4 of 7 years. It is the first DRL design to score above zero in any round. Its lead rests on two years:
  - **2020:** all five A2C seeds beat equal weight, two of them partly by holding 15–20% cash.
  - **2021:** one model, seed 42, made 21.1% against 11.9% for equal weight, trading 25.6× its capital and drifting 52% from equal weight. Built without seed 42, the ensemble scores −0.73. Without any other seed it stays at +0.30 to +0.76.

  With 48 designs now tried, its deflated Sharpe ratio is 0.12, against 0.11 for equal weight. The test years and the holdout are spent, so nothing here can be confirmed on unseen data.
- **The Mac replays BistKA's models.** Each of the 280 models (35 of them A2C) replayed its saved validation curve on the Mac to within 2.1 × 10⁻⁷ (relative), with stable-baselines3 2.8.0 on BistKA and 2.9.2 on the Mac.
- **BistKA can run a sweep.** The job ran 280 tasks in 23 h 42 min for 948 SHr. A PPO task took about 3 hours with 32 at once, an A2C task 0.54 hours. About 4,816 SHr are left, enough for about five more sweeps of this size.

## The arms

| Arm | Changed setting | Locked value | Arm value |
| --- | --- | ---: | ---: |
| Locked settings (BistKA) | none | | |
| A2C instead of PPO | algorithm | PPO | A2C (see below) |
| Learning rate 0.0001 | `learning_rate` | 0.0003 | 0.0001 |
| Learning rate 0.001 | `learning_rate` | 0.0003 | 0.001 |
| Entropy coefficient 0.01 | `ent_coef` | 0 | 0.01 |
| Discount 0.999 | `gamma` | 0.99 | 0.999 |
| GAE lambda 0.99 | `gae_lambda` | 0.95 | 0.99 |
| 512 steps per rollout | `n_steps` | 128 | 512 |

- **PPO arms:** the locked PPO settings are 128 steps per rollout, minibatches of 64, 10 epochs, clip range 0.2, learning rate 0.0003, discount 0.99, GAE lambda 0.95, no entropy bonus and normalized advantages. Each PPO arm changes one of these.
- **A2C arm:** it uses the project's A2C settings (`src/train.py`): 64 steps per rollout and SB3's A2C defaults. Those are learning rate 0.0007, GAE lambda 1.0, RMSprop and no advantage normalization, with the same discount, network, inputs and reward. So it changes the algorithm with its own defaults, not one number, as in the five-stock comparison.
- **Checks:** `tests/test_pit_hyperparameter_config.py` checks that each arm equals the locked variant except for its setting, and that the setting reaches the algorithm. Each saved model holds its arm's settings.
- **Designs counted:** the seven changed arms are designs 42–48 in the deflated Sharpe ratio. The BistKA retrain of the locked settings is a replicate, not a new design.

## Results (validation years 2016–2022, 100k timesteps, 5 seeds, 0.20% cost per side)

| Policy | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean a year | Chained | Sharpe | Deflated Sharpe (48) | Mean max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A2C instead of PPO, ensemble + band | 20.0% | 16.1% | −9.6% | 7.6% | −7.2% | 13.4% | 0.3% | 5.8% | 1.431 | 0.41 | 0.12 | −11.8% |
| 512 steps per rollout, ensemble + band | 20.4% | 15.8% | −9.6% | 7.5% | −8.5% | 11.0% | 0.7% | 5.3% | 1.385 | 0.37 | 0.10 | −12.3% |
| Learning rate 0.0001, ensemble + band | 19.6% | 16.8% | −9.6% | 8.4% | −9.4% | 11.4% | 0.0% | 5.3% | 1.380 | 0.37 | 0.10 | −12.4% |
| Learning rate 0.001, ensemble + band | 20.7% | 16.0% | −9.6% | 6.3% | −8.5% | 9.8% | 0.8% | 5.1% | 1.363 | 0.36 | 0.10 | −12.1% |
| GAE lambda 0.99, ensemble + band | 19.0% | 15.9% | −9.6% | 7.3% | −8.2% | 10.3% | 0.5% | 5.0% | 1.361 | 0.36 | 0.10 | −12.2% |
| Locked design (Mac run), ensemble + band | 19.9% | 15.8% | −10.0% | 7.4% | −8.7% | 10.0% | 0.7% | 5.0% | 1.357 | 0.36 | 0.10 | −12.2% |
| Locked settings (BistKA), ensemble + band | 19.9% | 16.3% | −9.8% | 7.0% | −9.4% | 9.8% | 0.7% | 4.9% | 1.347 | 0.35 | 0.09 | −12.4% |
| Discount 0.999, ensemble + band | 19.1% | 15.7% | −9.4% | 7.4% | −9.7% | 10.6% | 0.0% | 4.8% | 1.338 | 0.35 | 0.09 | −12.3% |
| Entropy coefficient 0.01, ensemble + band | 20.4% | 15.6% | −9.9% | 6.6% | −9.3% | 10.2% | 0.0% | 4.8% | 1.337 | 0.34 | 0.09 | −12.3% |
| A2C instead of PPO, single models | 19.2% | 15.1% | −10.4% | 6.0% | −6.4% | 12.7% | −0.4% | 5.1% | 1.370 | 0.37 | 0.10 | −12.2% |
| 512 steps per rollout, single models | 20.3% | 14.9% | −9.8% | 6.8% | −7.9% | 10.4% | 0.1% | 5.0% | 1.355 | 0.35 | 0.09 | −12.5% |
| GAE lambda 0.99, single models | 18.9% | 15.2% | −10.3% | 6.5% | −7.6% | 10.4% | −0.3% | 4.7% | 1.332 | 0.34 | 0.09 | −12.4% |
| Learning rate 0.001, single models | 19.1% | 15.5% | −10.2% | 5.9% | −7.3% | 9.8% | −0.2% | 4.7% | 1.329 | 0.34 | 0.09 | −12.5% |
| Learning rate 0.0001, single models | 19.6% | 15.5% | −10.3% | 6.6% | −8.1% | 10.4% | −0.6% | 4.7% | 1.332 | 0.34 | 0.09 | −12.6% |
| Locked design (Mac run), single models | 19.6% | 14.8% | −10.3% | 6.0% | −7.5% | 9.6% | −0.2% | 4.6% | 1.319 | 0.33 | 0.08 | −12.5% |
| Discount 0.999, single models | 18.6% | 14.6% | −10.0% | 6.4% | −7.8% | 10.0% | −1.0% | 4.4% | 1.307 | 0.32 | 0.08 | −12.4% |
| Entropy coefficient 0.01, single models | 20.1% | 14.5% | −10.4% | 5.7% | −8.2% | 9.9% | −1.1% | 4.4% | 1.301 | 0.32 | 0.08 | −12.6% |
| Locked settings (BistKA), single models | 19.0% | 14.7% | −10.3% | 6.0% | −8.6% | 9.4% | −0.3% | 4.3% | 1.295 | 0.31 | 0.08 | −12.6% |
| Equal weight, monthly | 22.2% | 16.5% | −10.0% | 6.5% | −8.5% | 11.9% | 0.7% | 5.6% | 1.407 | 0.38 | 0.11 | −12.7% |
| SET50 ETF, buy and hold | 24.5% | 18.2% | −6.5% | 5.7% | −11.8% | 12.1% | 7.8% | 7.1% | 1.549 | 0.50 | 0.17 | −11.2% |

"Chained" is the value of 1 baht over the seven years (for single models, the mean of the five seeds' chained curves). Single-model rows are the mean of five seeds; rows are sorted by Sharpe ratio within each group. The locked design's Mac rows are its five-seed run of 2026-11-25; every other learned row trained on BistKA in this job.

![Seed ensembles with the band, hyperparameter sensitivity, point-in-time SET50](figures/pit_hyperparameter_ensembles_chained_equity_20261203.png)

### Against the locked settings and equal weight

Sharpe difference with its 95% interval; bold where the interval excludes zero:

| Change | Single models vs locked (BistKA) | Ensembles vs locked (BistKA) | Single models vs equal weight | Ensembles vs equal weight |
| --- | ---: | ---: | ---: | ---: |
| Locked settings (BistKA) | | | **−0.067** (−0.112 to −0.032) | −0.032 (−0.064 to +0.006) |
| A2C instead of PPO | +0.056 (−0.005 to +0.116) | +0.061 (−0.002 to +0.119) | −0.011 (−0.085 to +0.048) | +0.030 (−0.028 to +0.092) |
| Learning rate 0.0001 | +0.024 (−0.005 to +0.057) | +0.022 (−0.009 to +0.054) | **−0.042** (−0.083 to −0.014) | −0.010 (−0.045 to +0.030) |
| Learning rate 0.001 | +0.026 (−0.080 to +0.137) | +0.016 (−0.095 to +0.124) | −0.041 (−0.161 to +0.065) | −0.016 (−0.126 to +0.096) |
| Entropy coefficient 0.01 | +0.005 (−0.024 to +0.029) | −0.006 (−0.038 to +0.020) | **−0.062** (−0.106 to −0.032) | **−0.037** (−0.069 to −0.008) |
| Discount 0.999 | +0.011 (−0.017 to +0.037) | −0.003 (−0.028 to +0.026) | **−0.055** (−0.098 to −0.025) | −0.035 (−0.065 to +0.008) |
| GAE lambda 0.99 | **+0.028** (+0.005 to +0.052) | +0.014 (−0.014 to +0.038) | **−0.039** (−0.084 to −0.010) | −0.018 (−0.051 to +0.017) |
| 512 steps per rollout | **+0.039** (+0.021 to +0.060) | +0.025 (−0.002 to +0.054) | **−0.028** (−0.062 to −0.004) | −0.006 (−0.035 to +0.028) |
| Locked design (Mac run) | +0.018 (−0.003 to +0.038) | +0.009 (−0.014 to +0.033) | **−0.049** (−0.093 to −0.018) | −0.022 (−0.054 to +0.016) |

- **Multiple comparisons:** against the locked settings, the one-sided p-values for "not better" are, for single models and ensembles:

  | Change | Single models | Ensembles |
  | --- | ---: | ---: |
  | 512 steps per rollout | below 0.001 | 0.036 |
  | GAE lambda 0.99 | 0.006 | 0.164 |
  | A2C instead of PPO | 0.038 | 0.029 |
  | Learning rate 0.0001 | 0.054 | 0.082 |
  | Every other arm | 0.21 or more | 0.21 or more |

  Holm's correction over the 14 comparisons keeps only the 512-step single models (threshold 0.0036 for the smallest).
- **Against the Mac run:** compared with the locked design's own Mac run instead, only the 512-step single models are ahead with an interval above zero (+0.021, +0.002 to +0.045). A2C's ensemble is +0.052 (−0.004 to +0.105).

## How the arms differ

| | Gross return a year | Cost drag a year | Turnover a year after entry | Average cash | Models above 15% cash | Seed spread | Distance from equal weight | Decision-7 score | Years ahead of equal weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Locked settings (BistKA), single | 5.2% | 0.93 pts | 3.5× | 4.6% | 4 of 35 | 0.99 pts | 7.6% | −1.05 | 0 |
| A2C instead of PPO, single | 6.5% | 1.39 pts | 5.5× | 5.6% | 5 of 35 | 1.73 pts | 12.1% | −0.49 | 2 |
| Learning rate 0.0001, single | 5.6% | 0.85 pts | 3.1× | 3.3% | 0 of 35 | 0.61 pts | 6.5% | −0.96 | 2 |
| Learning rate 0.001, single | 6.0% | 1.39 pts | 5.1× | 10.4% | 14 of 35 | 1.82 pts | 15.7% | −0.93 | 1 |
| Entropy coefficient 0.01, single | 5.5% | 1.14 pts | 4.5× | 5.0% | 3 of 35 | 1.13 pts | 9.5% | −1.73 | 1 |
| Discount 0.999, single | 5.3% | 0.89 pts | 3.3× | 5.5% | 5 of 35 | 1.12 pts | 8.2% | −1.74 | 1 |
| GAE lambda 0.99, single | 5.5% | 0.77 pts | 2.7× | 4.9% | 6 of 35 | 0.72 pts | 7.0% | −1.07 | 1 |
| 512 steps per rollout, single | 5.6% | 0.63 pts | 2.0× | 3.5% | 1 of 35 | 0.48 pts | 4.4% | −0.59 | 3 |
| Locked design (Mac run), single | 5.4% | 0.88 pts | 3.3× | 5.1% | 3 of 35 | 0.93 pts | 7.5% | −0.96 | 1 |
| Locked settings (BistKA), ensemble + band | 5.3% | 0.34 pts | 0.7× | 4.4% | | | 6.6% | −0.21 | 2 |
| A2C instead of PPO, ensemble + band | 6.4% | 0.64 pts | 2.0× | 5.1% | | | 9.9% | **+0.41** | 4 |
| Learning rate 0.0001, ensemble + band | 5.6% | 0.34 pts | 0.7× | 3.2% | | | 6.3% | −0.47 | 3 |
| Learning rate 0.001, ensemble + band | 5.9% | 0.78 pts | 2.6× | 10.6% | | | 15.0% | −0.25 | 3 |
| Entropy coefficient 0.01, ensemble + band | 5.2% | 0.36 pts | 0.8× | 4.9% | | | 7.2% | −0.86 | 2 |
| Discount 0.999, ensemble + band | 5.1% | 0.34 pts | 0.6× | 5.5% | | | 7.3% | −0.77 | 2 |
| GAE lambda 0.99, ensemble + band | 5.4% | 0.33 pts | 0.6× | 5.2% | | | 7.1% | −0.18 | 3 |
| 512 steps per rollout, ensemble + band | 5.6% | 0.31 pts | 0.5× | 3.9% | | | 5.8% | −0.02 | 3 |
| Locked design (Mac run), ensemble + band | 5.3% | 0.32 pts | 0.6× | 5.4% | | | 7.2% | −0.16 | 1 |

The seed spread is the standard deviation of a fold's return across the five seeds. The decision-7 score is the median over years of the annualized log return above equal weight, in points a year (`scripts/rank_final_candidates.py`).

- **Settings that keep the policy near its start do a little better as single models.** With 512 steps per rollout, PPO runs the same number of gradient steps as with 128 (minibatches of 64, 10 epochs). But it makes a quarter as many policy updates, and each update's movement is limited by the clip range. With learning rate 0.0001, every step is smaller. Both arms stay nearer equal weight (4.4% and 6.5% away, against 7.6%), trade less (2.0× and 3.1× against 3.5×) and spread less across seeds (0.48 and 0.61 points against 0.99). Their gain over the locked settings comes from lower costs and fewer stray tilts, not from a better tilt: both still trail equal weight.
- **Settings that move it further spread the seeds.** Learning rate 0.001 drove 14 of 35 models above 15% cash (10.4% on average) and spread the seeds most (1.82 points), as three times the training did at 300k. A2C tilts further (12.1% from equal weight) and trades more. Both have the widest intervals in the table.
- **The entropy bonus and the longer discount cost a little.** Both arms' single models made 4.4% a year. Their ensembles have the lowest decision-7 scores of the PPO arms (−0.86 and −0.77).
- **Tilts stay small:** the daily returns of every arm correlate 0.973–0.999 with equal weight. The largest member weight averages 2.4–4.9% over the rebalances.

## The A2C ensemble's lead

| A2C ensemble + band | Decision-7 score | Years ahead | Mean a year |
| --- | ---: | ---: | ---: |
| All five seeds | +0.41 | 4 | 5.8% |
| Without seed 42 | −0.73 | 3 | 5.4% |
| Without seed 43 | +0.34 | 4 | 6.1% |
| Without seed 44 | +0.76 | 5 | 5.8% |
| Without seed 45 | +0.30 | 4 | 5.7% |
| Without seed 46 | +0.41 | 4 | 5.8% |

Each row is the ensemble with the band rebuilt from four of the five seeds and scored with the same rule. Each was rebuilt from the saved models, which replayed their curves first.

- **By year:** the full ensemble's log return against equal weight is −1.75, −0.36, +0.40, +1.03, +1.48, +1.32 and −0.41 points for 2016 to 2022. Without 2020 and 2021 it trails equal weight by 0.22 points a year.
- **2020:** all five A2C seeds beat equal weight, by +0.2 to +4.7 points. Seeds 45 and 46 held 15% and 20% cash over the year, against 0–8% for the locked settings' models.
- **2021:** only seed 42 beat equal weight, by +9.2 points, while the other four trailed by 0.7–1.7 points. That model traded 25.6× its capital after entry and drifted 52% from equal weight; its largest weight averaged 9.4%. It earned 27.7% before costs and 21.1% after. Without it, the ensemble's 2021 turns from +1.32 to −1.24 points, and its score from +0.41 to −0.73.
- **Single models:** A2C's own single models score −0.49, ahead of equal weight in 2 of 7 years. Averaged over the years, seeds 43, 44 and 46 trail equal weight by 0.9–1.0 points. Seed 42 is ahead by 0.3 points, all of it from 2021, and seed 45 by 0.03.

## Reading the result

- **RQ1: the negative result does not come from the settings.** None of the seven changes beats equal weight significantly, as single models or as an ensemble. The BistKA retrain of the locked settings trails it as well. The best arm is level with it. Untuned defaults were not what held the design back.
- **RQ4: on the index, A2C is level with PPO or a little ahead, not clearly better.** A2C is ahead of PPO by about 0.06 in Sharpe ratio, but the intervals touch zero, and the result does not survive the correction for 14 comparisons. It trains about 5.5 times faster on BistKA. On five stocks at 100k it was behind PPO (−0.11, −0.26 to +0.04), and at 300k ahead (+0.14, −0.04 to +0.34), neither significantly. So no algorithm has been shown better than the other.
- **Decision-7 is not a new selection.** The A2C ensemble is the first DRL design to score above zero. But it is the best of 48 designs, its score depends on one model's 2021, and it is not significantly ahead of equal weight. The rule was fixed for a selection made before the test years. Those years and the holdout are now spent, so a claim for A2C would need years this work has not touched. The locked design and its results stay as recorded.
- **RQ6: BistKA ran a tuning sweep.** Eight settings × 35 models took one day and about a tenth of the original budget. The models replay on the Mac. The sweep varied one setting at a time; a joint search would need several such jobs.

## Compute

- **Job 4732:** 23 h 42 min on 32 CPUs of `bistka-compute-01` (2026-12-02 18:11:42 to 2026-12-03 17:53:27), 948 SHr at 40 SHr an hour (56,870 billing minutes). Peak memory was 32.1 GiB of the 80 GB requested; 729 CPU-hours were used of 758 allocated. 311,036 of 600,000 billing minutes are used, about 4,816 SHr left. The estimate was 24–27 hours and 950–1,100 SHr.
- **Smoke stage:** 8 tasks at 3,000 timesteps passed in two minutes; then all 280 tasks finished, none `FAILED`, and `pool_4732.err` is empty.
- **Task times with 32 at once:**

  | Arm | Mean | Longest |
  | --- | ---: | ---: |
  | A2C | 0.54 h | 0.58 h |
  | 512 steps per rollout | 2.77 h | 3.05 h |
  | GAE lambda 0.99 | 2.81 h | 3.03 h |
  | Discount 0.999 | 2.88 h | 3.06 h |
  | Locked settings | 2.98 h | 3.05 h |
  | Entropy coefficient 0.01 | 2.98 h | 3.05 h |
  | Learning rate 0.0001 | 3.01 h | 3.05 h |
  | Learning rate 0.001 | 3.02 h | 3.05 h |

  The PPO arms' shorter means come from tasks that ran near the end, with fewer others beside them.

- **Copy and check:** 2,800 files (238 MB, models included) in 13 seconds; every SHA-256 matched BistKA's.
- **Analysis on the Mac:** the eight ensembles took about 20 seconds each, three at a time. The diagnostics, both aggregations and decision-7 took about 4.5 minutes; the leave-one-seed-out check under a minute.
- **Connection:** the BistKA sign-in dropped twice while the job ran, probably when the Mac slept, and the user signed in again each time. The job itself was not affected.

## Files

- `~/drl_runs/pit_hyperparameter_cashcap_bistka_20261202/`: the 280 models and their validation outputs, as copied from BistKA.
- `~/drl_runs/pit_hp_{locked,a2c,lr1e4,lr1e3,ent001,gamma0999,gae099,nsteps512}_ensemble_20261203/`: the seed ensembles with the band, their replay checks and diagnostics.
- `~/drl_runs/pit_hp_a2c_leave_one_seed_20261203/`: the A2C ensemble rebuilt without each seed, its candidate file and decision-7 scores.
- `~/drl_runs/pit_walk_forward_combined_hyperparameter_20261203/`: everything combined.
  - Summary, fold returns and metrics.
  - Significance against equal weight, the BistKA locked settings and the Mac locked run (single and ensemble).
  - Single-model diagnostics and the figure.
  - `ensembles_only/` and `decision7/`.
- `~/drl_runs/logs_hp_20261203/`: the pool log, BistKA's SHA-256 manifest and the analysis logs.
- `config/hyperparameter_candidates_20261203.yaml`: decision-7 inputs.

## Commands

```bash
R=~/drl_runs; V=pit_plan_weekly_lstm_shared_cashcap; B=pit_cashcap_hp_locked
S=$R/pit_hyperparameter_cashcap_bistka_20261202; O=$R/pit_walk_forward_combined_hyperparameter_20261203
ARMS=(locked a2c lr1e4 lr1e3 ent001 gamma0999 gae099 nsteps512)
# On BistKA (job 4732)
sbatch --mem=80G --time=2-00:00:00 --job-name=drl_pool_hp \
  --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261202.tasks slurm/walk_forward_pool.sbatch
# On the Mac, after copying the result folder and checking its SHA-256
for a in $ARMS; do
  python -m scripts.evaluate_pit_seed_ensemble --config config/pit_hyperparameter_cashcap.yaml --source-run $S \
    --variant pit_cashcap_hp_$a --seeds 42 43 44 45 46 --output-dir $R/pit_hp_${a}_ensemble_20261203 \
    --band 0.005 --modes ensemble_band
  python -m scripts.walk_forward_agent_diagnostics --run-dir $R/pit_hp_${a}_ensemble_20261203 \
    --variant pit_cashcap_hp_${a}_ensemble_band --prefix diagnostics_ensemble_band
  python -m scripts.walk_forward_agent_diagnostics --run-dir $S --variant pit_cashcap_hp_$a --output-dir $O \
    --prefix diagnostics_single_$a
done
python -m scripts.aggregate_walk_forward_reward --run-dir $S \
  --extra-run-dirs $R/pit_hp_${^ARMS}_ensemble_20261203 \
    $R/pit_walk_forward_cash_cap_100k_5seeds_20261125 $R/pit_cash_cap_ensemble_100k_5seeds_20261125 \
  --variants pit_cashcap_hp_${^ARMS} $V --seeds 42 43 44 45 46 --n-trials 48 --output-dir $O \
  --references pit_equal_weight_monthly $B ${B}_ensemble_band $V ${V}_ensemble_band
python -m scripts.aggregate_walk_forward_reward --run-dir $S \
  --extra-run-dirs $R/pit_hp_${^ARMS}_ensemble_20261203 $R/pit_cash_cap_ensemble_100k_5seeds_20261125 \
  --variants --n-trials 48 --output-dir $O/ensembles_only \
  --references pit_equal_weight_monthly ${B}_ensemble_band ${V}_ensemble_band
python -m scripts.rank_final_candidates --candidates config/hyperparameter_candidates_20261203.yaml --base $R \
  --output-dir $O/decision7
# The A2C ensemble without one seed (repeat for each seed)
python -m scripts.evaluate_pit_seed_ensemble --config config/pit_hyperparameter_cashcap.yaml --source-run $S \
  --variant pit_cashcap_hp_a2c --seeds 43 44 45 46 --output-dir $R/pit_hp_a2c_leave_one_seed_20261203/without_42 \
  --band 0.005 --modes ensemble_band
```
