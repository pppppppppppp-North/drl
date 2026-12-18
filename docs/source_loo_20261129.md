# Leaving One Data Source Out of the Locked Point-in-Time Design (RQ2/RQ3)

Date: 2026-11-29
Status: **done, validation years 2016–2022 only.** The locked design and its test-year and holdout results are unchanged; this is a check made after them, not a new selection.
Run: BistKA job `4609` (175 tasks, 2026-11-28 09:14 to 2026-11-29 03:43; [HPC log](../hpc/hpc_sync_status.md)). Config `config/pit_source_loo_cashcap.yaml` (commit `1bf4b28`); pool `slurm/pools/bistka_20261128.tasks`. The arm without the sector is job 4528's all-sources arm ([report](source_ablation_20261127.md)).

## Summary

- **Question (RQ2/RQ3):** with all five sources switched on, does the agent need any one of them? The all-sources arm gets the technical indicators, the dated sector inputs, the SET50 ETF market inputs, the BOT policy rate and the macro proxies. Each other arm leaves one source out and is trained from scratch. Everything else is held fixed: the 30-session window per member, the shared LSTMs, the shared-weight actor, sticky slots, the 20% cash cap, the plan reward, weekly decisions, 0.20% cost per side, 100k timesteps, seeds 42–46 and folds 2016–2022. All six arms trained on BistKA.
- **No source is needed.** Leaving one out changes the Sharpe ratio by −0.020 to +0.003 for the single models and by −0.031 to +0.026 for the seed ensembles, against the all-sources arm. None of the ten differences is significant. The largest drops come from leaving out the policy rate (−0.020 single, −0.022 ensemble) and the technical indicators (−0.018, −0.031). Leaving out the sector raises the ensemble's Sharpe a little (+0.026, −0.005 to +0.055).
- **All five sources do not beat equal weight.** The all-sources ensemble with the band made 5.1% a year (Sharpe 0.38), against 5.6% (0.38) for equal weight: a Sharpe difference of +0.002 (−0.041 to +0.046). Its single models made 4.6% (0.35) and trail equal weight significantly (−0.034, −0.087 to −0.002). It is ahead of the locked design by +0.015 (single) and +0.024 (ensemble), neither significant.
- **The agent reads its stock inputs, hardly its market inputs.** Shuffling a group across sessions moves the all-sources portfolio by 3.0% for the technical inputs and 1.4% for the sector inputs, but by only 0.7–0.9% for the ETF, policy-rate and macro inputs. Holding the technical inputs at their training mean raises the return by 0.25 points a year (25 of 35 models), as it did for the locked design and the sector arm.
- **Together, the market-level sources raise cash.** The all-sources models held 8.6% cash on average, and 10 of 35 held more than 15% over their year, against 5.1% and 3 of 35 for the locked design. Leaving out the ETF, the policy rate or the macro proxies lowered cash to 4.5–5.9%; leaving out the technical indicators or the sector did not. The cash barely follows the market inputs from day to day, so it is mostly a level the models learned.
- **Decision-7 still selects equal weight.** The all-sources ensemble scores best of the 14 designs here (−0.11 points a year, ahead of equal weight in 3 of 7 years), just ahead of the locked ensemble (−0.16). No design scores above zero. With 41 designs now tried on these years, the all-sources ensemble's deflated Sharpe ratio is 0.12, the same as equal weight's.
- **The Mac replays BistKA's models.** Each of the 175 models replayed its saved validation curve on the Mac to within 2.5 × 10⁻⁸ (relative), as job 4528's did (4.0 × 10⁻⁸). So the inputs built on BistKA (Python 3.12, pandas 3.0) match the Mac's (Python 3.11).

## The arms

| Arm | Stock inputs | Market-level inputs | Inputs per member | Observation size |
| --- | --- | --- | ---: | ---: |
| All five sources | 11 technical + 4 sector | ETF (5) + policy rate (5) + macro (8) | 34 | 51,051 |
| Without the SET50 ETF inputs | 11 technical + 4 sector | policy rate + macro | 29 | 43,551 |
| Without the policy rate | 11 technical + 4 sector | ETF + macro | 29 | 43,551 |
| Without the macro proxies | 11 technical + 4 sector | ETF + policy rate | 26 | 39,051 |
| Without the technical indicators | daily return + 4 sector | ETF + policy rate + macro | 24 | 36,051 |
| Without the sector (job 4528) | 11 technical | ETF + policy rate + macro | 30 | 45,051 |
| Technical + ETF market (locked) | 11 technical | ETF | 17 | 25,551 |

The technical inputs are the locked design's eleven: the daily return and ten indicators. The arm without the technical indicators keeps the daily return, so each member's LSTM still sees its own prices. The sector inputs are the four of `src/features/pit_sector_context.py` ([report](sector_inputs_20261127.md)); the policy-rate and macro inputs are job 4528's, lagged to their release and a further session by the environment. `tests/test_pit_source_loo_config.py` checks that each arm equals job 4528's all-sources arm except for these inputs. Before submission, each arm's tradable set and dates matched the locked design's on all 14 training and validation windows.

## Results (validation years 2016–2022, 100k timesteps, 5 seeds, 0.20% cost per side)

| Policy | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean a year | Chained | Sharpe | Mean max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Without the sector (job 4528), ensemble + band | 19.7% | 15.6% | −8.7% | 7.2% | −6.4% | 10.7% | 0.3% | 5.5% | 1.406 | 0.41 | −11.4% |
| All five sources, ensemble + band | 19.9% | 15.3% | −8.9% | 6.8% | −8.0% | 10.3% | 0.6% | 5.1% | 1.373 | 0.38 | −11.6% |
| Without the SET50 ETF inputs, ensemble + band | 20.3% | 16.0% | −9.6% | 6.4% | −7.1% | 10.3% | 0.3% | 5.2% | 1.378 | 0.38 | −11.9% |
| Without the macro proxies, ensemble + band | 20.7% | 15.2% | −9.9% | 7.3% | −8.0% | 10.6% | 0.5% | 5.2% | 1.373 | 0.38 | −12.0% |
| Without the policy rate, ensemble + band | 20.2% | 15.8% | −9.5% | 6.7% | −8.2% | 10.4% | −0.2% | 5.0% | 1.358 | 0.36 | −12.3% |
| Technical + ETF market (locked), ensemble + band | 19.9% | 15.8% | −10.0% | 7.4% | −8.7% | 10.0% | 0.7% | 5.0% | 1.357 | 0.36 | −12.2% |
| Without the technical indicators, ensemble + band | 18.3% | 16.1% | −9.0% | 7.1% | −9.6% | 10.5% | 0.6% | 4.9% | 1.345 | 0.35 | −12.0% |
| Without the sector (job 4528), single models (mean of 5 seeds) | 18.3% | 14.2% | −9.5% | 5.8% | −6.5% | 10.1% | −0.5% | 4.6% | 1.325 | 0.35 | −11.7% |
| All five sources, single models | 19.3% | 14.3% | −9.5% | 5.8% | −7.1% | 9.4% | −0.3% | 4.6% | 1.324 | 0.35 | −11.8% |
| Without the macro proxies, single models | 19.0% | 14.5% | −9.9% | 6.2% | −7.8% | 9.9% | 0.0% | 4.5% | 1.320 | 0.34 | −12.1% |
| Without the SET50 ETF inputs, single models | 19.4% | 14.0% | −10.3% | 5.4% | −6.8% | 10.1% | −0.3% | 4.5% | 1.315 | 0.34 | −12.3% |
| Technical + ETF market (locked), single models | 19.6% | 14.8% | −10.3% | 6.0% | −7.5% | 9.6% | −0.2% | 4.6% | 1.319 | 0.33 | −12.5% |
| Without the technical indicators, single models | 17.5% | 15.4% | −9.3% | 6.4% | −8.8% | 9.9% | −0.2% | 4.4% | 1.311 | 0.33 | −12.1% |
| Without the policy rate, single models | 19.4% | 14.8% | −10.6% | 5.2% | −7.0% | 10.2% | −0.7% | 4.5% | 1.310 | 0.33 | −12.5% |
| Equal weight, monthly | 22.2% | 16.5% | −10.0% | 6.5% | −8.5% | 11.9% | 0.7% | 5.6% | 1.407 | 0.38 | −12.7% |
| SET50 ETF, buy and hold | 24.5% | 18.2% | −6.5% | 5.7% | −11.8% | 12.1% | 7.8% | 7.1% | 1.549 | 0.50 | −11.2% |

"Chained" is the value of 1 baht over the seven years (for single models, the mean of the five seeds' chained curves). The locked design's rows are its five-seed run of 2026-11-25 on the Mac; every other learned row trained on BistKA.

![Seed ensembles with the band, leaving one data source out, point-in-time SET50](figures/pit_source_loo_ensembles_chained_equity_20261129.png)

### Leaving one source out

Sharpe difference against the all-sources arm trained in the same job, with its 95% interval:

| Source left out | Single models | Seed ensembles + band |
| --- | --- | --- |
| SET50 ETF inputs | −0.010 (−0.050 to +0.025) | 0.000 (−0.049 to +0.034) |
| BOT policy rate | −0.020 (−0.048 to +0.008) | −0.022 (−0.057 to +0.010) |
| Macro proxies | −0.006 (−0.033 to +0.020) | −0.005 (−0.037 to +0.021) |
| Technical indicators (the daily return stays) | −0.018 (−0.073 to +0.053) | −0.031 (−0.087 to +0.042) |
| Dated sector (job 4528's all-sources arm) | +0.003 (−0.021 to +0.031) | +0.026 (−0.005 to +0.055) |

The sector row compares two BistKA jobs. Apart from the sector option itself, their code differs only in an encoder option left at its default, and the shared actor's LSTM path was checked to be bit-identical between them before job 4609 was submitted.

### Against equal weight and the locked design

| Comparison | Sharpe difference | 95% interval | Significant? |
| --- | ---: | --- | --- |
| All five sources, ensemble − equal weight | +0.002 | −0.041 to +0.046 | no |
| All five sources, single − equal weight | −0.034 | −0.087 to −0.002 | yes (worse) |
| All five sources, ensemble − locked ensemble | +0.024 | −0.015 to +0.059 | no |
| All five sources, single − locked single | +0.015 | −0.016 to +0.043 | no |
| Without the sector, ensemble − locked ensemble | +0.051 | +0.002 to +0.089 | yes (better) |

- **Equal weight:** no ensemble differs from it significantly (−0.028 to +0.029). Every arm's single models trail it (−0.031 to −0.054). Four of the six single-model arms do so significantly: all five sources, and without the policy rate, the macro proxies or the technical indicators (the last only just, with an upper bound of −0.00004).
- **The locked design:** these comparisons cross platforms, since the locked design trained on the Mac. The replay check above shows that the inputs match. The one significant difference, job 4528's all-sources ensemble, was already reported on 2026-11-27 as one of many designs; adding the sector to that arm halves it, to +0.024.
- **Deflated Sharpe ratios,** counting 41 designs tried on these validation years (the earlier 36 and these five): 0.12 for the all-sources ensemble, 0.13 for the ensemble without the sector, 0.12 for equal weight and 0.18 for the ETF.

## How the arms differ

| | Gross return a year | Cost drag a year | Turnover a year after entry | Average cash | Models above 15% cash | Seed spread | Distance from equal weight | Decision-7 score | Years ahead of equal weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All five sources, single | 5.4% | 0.82 pts | 3.0× | 8.6% | 10 of 35 | 1.03 pts | 9.8% | −1.00 | 2 |
| Without the SET50 ETF inputs, single | 5.7% | 1.26 pts | 5.0× | 5.5% | 7 of 35 | 1.23 pts | 9.8% | −1.13 | 1 |
| Without the policy rate, single | 5.6% | 1.17 pts | 4.6× | 4.5% | 5 of 35 | 1.20 pts | 7.8% | −1.47 | 1 |
| Without the macro proxies, single | 5.7% | 1.17 pts | 4.6× | 5.9% | 6 of 35 | 1.18 pts | 9.7% | −0.74 | 2 |
| Without the technical indicators, single | 5.1% | 0.70 pts | 2.4× | 8.7% | 8 of 35 | 0.86 pts | 9.4% | −0.89 | 1 |
| Without the sector (job 4528), single | 5.6% | 1.02 pts | 4.0× | 9.5% | 12 of 35 | 1.15 pts | 11.9% | −1.22 | 2 |
| Technical + ETF market (locked), single | 5.4% | 0.88 pts | 3.3× | 5.1% | 3 of 35 | 0.93 pts | 7.5% | −0.96 | 1 |
| All five sources, ensemble + band | 5.4% | 0.30 pts | 0.5× | 8.2% | | | 9.2% | **−0.11** | 3 |
| Without the SET50 ETF inputs, ensemble + band | 5.7% | 0.46 pts | 1.2× | 4.6% | | | 7.2% | −0.45 | 2 |
| Without the policy rate, ensemble + band | 5.4% | 0.37 pts | 0.8× | 4.9% | | | 6.5% | −0.66 | 3 |
| Without the macro proxies, ensemble + band | 5.6% | 0.39 pts | 0.9× | 5.6% | | | 7.9% | −0.24 | 3 |
| Without the technical indicators, ensemble + band | 5.2% | 0.30 pts | 0.5× | 8.4% | | | 9.4% | −0.36 | 2 |
| Without the sector (job 4528), ensemble + band | 5.8% | 0.31 pts | 0.6× | 9.1% | | | 10.3% | −0.41 | 3 |
| Technical + ETF market (locked), ensemble + band | 5.3% | 0.32 pts | 0.6× | 5.4% | | | 7.2% | −0.16 | 1 |

The seed spread is the standard deviation of a fold's return across the five seeds. The decision-7 score is the median over years of the annualized log return above equal weight, in points a year (`scripts/rank_final_candidates.py`).

- **Cash:** the three arms that keep the ETF, policy-rate and macro inputs together (all five sources, and without the technical indicators or the sector) hold 8.6–9.5% cash in their single models; the three that drop one of them hold 4.5–5.9%. The extra cash cost the all-sources ensemble in rising years (19.9% against 22.2% for equal weight in 2016) and helped a little in 2020 (−8.0% against −8.5%).
- **Trading:** without the ETF, the policy rate or the macro proxies, the single models traded more (4.6–5.0× a year after entry against 3.0×) and paid more in costs (1.17–1.26 points against 0.82). Before costs they earned a little more (5.6–5.7% against 5.4%), so after costs they ended level.
- **Tilts stay small:** daily returns correlate 0.992–0.999 with equal weight, and the largest member weight averages 2.3–3.2% over the rebalances.

## Does the all-sources agent use its inputs?

`scripts/pit_feature_group_attribution.py` re-ran each of the all-sources arm's 35 models on its validation year with one group of inputs shuffled across sessions (five times) or held at its training mean, the model unchanged. Every model first replayed its saved curve (largest gap 6 × 10⁻⁹).

| Group | Inputs | Portfolio shift, shuffled | Return change, shuffled | Portfolio shift, at mean | Return change, at mean | Models with a higher return, at mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Technical | 11 | 3.0% | +0.15 pts | 2.7% | +0.25 pts | 25 of 35 |
| Sector | 4 | 1.4% | 0.00 pts | 1.2% | +0.01 pts | 18 of 35 |
| Macro proxies | 8 | 0.9% | −0.05 pts | 0.9% | −0.02 pts | 19 of 35 |
| SET50 ETF | 5 | 0.7% | −0.04 pts | 0.7% | −0.03 pts | 17 of 35 |
| Policy rate | 5 | 0.7% | −0.02 pts | 1.6% | +0.09 pts | 21 of 35 |

The portfolio shift is the mean half-L1 distance between the intact and changed stock weights at each decision.

- **The stock inputs move the portfolio most.** The technical inputs move it most (1.0–7.4% by model when shuffled), then the sector inputs. The three market-level groups each move it by under 1% on average.
- **The technical tilts cost a little.** Held at their training mean, the technical inputs no longer tell the stocks apart (only the four sector inputs still do), and that raises the return by 0.25 points a year for 25 of 35 models. The locked design (+0.5 points, 17 of 21 models), the sector arm (+0.30 points, 22 of 35) and the price-only arm (+0.26 points, 26 of 35) showed the same.
- **Cash follows the policy rate's level for a few models, not the day-to-day inputs.** Shuffling any group changes a model's average cash by at most 1.1 points. Holding the policy-rate inputs at their training mean changes it by more than 2 points for three models, and by 9.8 points for one (2018, seed 46).

## Reading the result

- **RQ2: no source adds measurable value, whichever way it is tested.** Adding sources one at a time to the technical inputs (job 4528), stripping the inputs to the daily return (2026-11-28), adding the sector (2026-11-27) and now leaving each source out of all five: none of these differences, measured within one platform, is significant. The richest agent, with all five sources, is level with equal weight as an ensemble and behind it as single models.
- **RQ3: no single source is needed.** Whichever source is left out, the retrained agent does as well. The trained all-sources agent reads its stock inputs most, and its technical tilts cost a little. The market-level sources mostly shape how much cash it learns to hold.
- **Why so little changes:** every design stays close to equal weight. The shared-weight actor spreads across an effective 43–44 of the 44.5 members tradable on an average day. With so little tilt, the inputs can change little except cash, and the cap keeps that below 20%.
- **Not a new selection:** the all-sources ensemble now scores best on decision-7. But its score is below zero, it is one of 41 designs, and it is not significantly better than the locked ensemble. The locked design and its test-year and holdout results stay as recorded.

## Compute

- **Job 4609:** 18 h 29 min on 32 CPUs of `bistka-compute-01` (09:14:26 to 03:43:08), 739 SHr at 40 SHr an hour; peak memory 41.9 GiB of the 80 GB requested; 563 CPU-hours used of 591 allocated. About 5,764 SHr are left.
- **Task times:** with 32 tasks at once a task took 3.1–3.6 hours (median 3.5). The last 15 tasks (14 of them from the arm without the technical indicators) ran with no others for most of their time and took 1.1–1.5 hours, against 3.1 hours for that arm's tasks with 32 at once. So the node finished about as many of them an hour with 15 running as with 32 (about 10–11). The 32 CPUs are 16 cores with two hyperthreads each, and the second thread added little.
- **Copy and check:** 1,750 files (356 MB, models included) in 12 seconds; every SHA-256 matched BistKA's.
- **Analysis on the Mac:** the five ensembles took about 30 seconds each; diagnostics, aggregation and decision-7 about 4 minutes; the attribution 3 minutes on three workers.

## Files

- `~/drl_runs/pit_source_loo_cashcap_bistka_20261128/`: the 175 models and their validation outputs, as copied from BistKA.
- `~/drl_runs/pit_src_{all_sector,loo_etf,loo_policy,loo_macro,loo_technical}_ensemble_20261129/`: the seed ensembles with the band, their replay checks and diagnostics.
- `~/drl_runs/pit_walk_forward_combined_source_loo_20261129/`: summary, fold returns, metrics, significance against equal weight, the all-sources arm and the locked design (single and ensemble), single-model diagnostics, the figure, `ensembles_only/` and `decision7/`.
- `~/drl_runs/pit_attribution_loo_20261129/`: the attribution, per year and merged.
- `~/drl_runs/logs_loo_20261129/`: the pool log, BistKA's SHA-256 manifest and its check, and the analysis logs.
- `config/source_loo_candidates_20261129.yaml`: decision-7 inputs.

## Commands

```bash
R=~/drl_runs; V=pit_plan_weekly_lstm_shared_cashcap; F=pit_cashcap_src_all_sector
S=$R/pit_source_loo_cashcap_bistka_20261128; O=$R/pit_walk_forward_combined_source_loo_20261129
# On BistKA (job 4609)
sbatch --mem=80G --time=2-00:00:00 --job-name=drl_pool_loo \
  --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261128.tasks slurm/walk_forward_pool.sbatch
# On the Mac, after copying the result folder and checking its SHA-256
for a in all_sector loo_etf loo_policy loo_macro loo_technical; do
  python -m scripts.evaluate_pit_seed_ensemble --config config/pit_source_loo_cashcap.yaml --source-run $S \
    --variant pit_cashcap_src_$a --seeds 42 43 44 45 46 --output-dir $R/pit_src_${a}_ensemble_20261129 --band 0.005 --modes ensemble_band
  python -m scripts.walk_forward_agent_diagnostics --run-dir $R/pit_src_${a}_ensemble_20261129 \
    --variant pit_cashcap_src_${a}_ensemble_band --prefix diagnostics_ensemble_band
  python -m scripts.walk_forward_agent_diagnostics --run-dir $S --variant pit_cashcap_src_$a --output-dir $O --prefix diagnostics_single_$a
done
python -m scripts.aggregate_walk_forward_reward --run-dir $S \
  --extra-run-dirs $R/pit_src_{all_sector,loo_etf,loo_policy,loo_macro,loo_technical}_ensemble_20261129 \
    $R/pit_source_ablation_cashcap_bistka_20261126 $R/pit_src_all_ensemble_20261127 $R/pit_src_technical_ensemble_20261127 \
    $R/pit_walk_forward_cash_cap_100k_5seeds_20261125 $R/pit_cash_cap_ensemble_100k_5seeds_20261125 \
  --variants $F pit_cashcap_src_loo_etf pit_cashcap_src_loo_policy pit_cashcap_src_loo_macro pit_cashcap_src_loo_technical \
    pit_cashcap_src_all pit_cashcap_src_technical $V \
  --seeds 42 43 44 45 46 --n-trials 41 --output-dir $O \
  --references pit_equal_weight_monthly $F ${F}_ensemble_band $V ${V}_ensemble_band
python -m scripts.rank_final_candidates --candidates config/source_loo_candidates_20261129.yaml --base $R --output-dir $O/decision7
for y in 2016 2017 2018 2019 2020 2021 2022; do
  python -m scripts.pit_feature_group_attribution --config config/pit_source_loo_cashcap.yaml --run-dir $S \
    --variant $F --fold-years $y --output-dir $R/pit_attribution_loo_20261129/fold_$y
done
```

The aggregation was run with `--title` and `--labels` for the figures, labelling only the single models in the full figure (its palette has twelve colours). The ensembles-only figure is the same command over the five new ensembles, job 4528's all-sources ensemble and the locked ensemble, with `--variants` given no names and `--output-dir $O/ensembles_only`. The merged attribution files concatenate the seven years and apply the script's `summarize`.
