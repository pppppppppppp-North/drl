# The LSTM Forecast Benchmark with Five Seeds (point-in-time SET50, RQ1)

Date: 2026-12-02
Status: **done, validation years 2016–2022 only.** A check made after the test and holdout stages, not a new selection; the locked design and its results stay as recorded.
Run: `scripts/pit_lstm_forecast_baseline.py` on the Mac, 35 fits in 3.4 minutes (`~/drl_runs/pit_lstm_forecast_5seeds_20261202/`). The method is unchanged from the first run ([report](pit_walk_forward_20261107.md#follow-up-lstm-forecast-benchmark-2026-11-11)).

## Summary

- **Why:** the LSTM forecaster is the strongest benchmark on the point-in-time index (8.1% a year), but it had three seeds (42–44), and its seeds disagreed widely. Every DRL design now has five, so seeds 45 and 46 were added. The stride, the ten holdings and the network were fixed before the first run and are unchanged.
- **The first three seeds reproduce exactly.** Rerun in a new folder, seeds 42–44 gave the same curves as on 2026-11-11 (largest gap 0 on 8,500 rows) and the same forecasts.
- **With five seeds it still has the highest mean, and still not significantly.** It made 7.9% a year (8.1% with three seeds), against 5.6% for equal weight, 7.1% for the ETF and 5.0% for the locked DRL ensemble. Its Sharpe ratio, 0.46, is +0.08 above equal weight (−0.21 to +0.35), −0.04 below the ETF (−0.40 to +0.30) and +0.10 above the locked ensemble (−0.19 to +0.37). None of these differences is significant.
- **The lead still rests on 2020, and the new seeds split.** In 2020 the five seeds made +31.2%, +16.1%, −14.9%, −10.6% and +15.1%. Outside 2020 the forecaster made 8.0% a year, the same as equal weight (8.0%) and below the ETF (10.3%). The seed standard deviation of its yearly returns averages 5.9 points, against about 1 point for the DRL designs.
- **Decision-7 still ranks it below the DRL ensembles.** Its score rises from −2.47 to −1.64 points a year with five seeds, behind the all-sources ensemble (−0.11) and the locked ensemble (−0.16). Equal weight is still selected. As on 2026-11-25, minimum variance (+1.15) and momentum (+0.03) score just above zero. They are baselines, scored for comparison only, and the rule never selects them.

## Results (validation years, net of 0.20% cost per side)

| Strategy | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean a year | Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM forecast, top ten monthly (mean of 5 seeds) | 18.1% | 20.6% | −11.3% | 14.4% | 7.4% | 9.0% | −2.8% | **7.9%** | 0.46 |
| Seed standard deviation | 5.5 | 2.7 | 4.7 | 2.2 | 19.5 | 5.0 | 1.6 | 5.9 | |
| SET50 ETF, buy and hold | 24.5% | 18.2% | −6.5% | 5.7% | −11.8% | 12.1% | 7.8% | 7.1% | 0.50 |
| Equal weight, monthly | 22.2% | 16.5% | −10.0% | 6.5% | −8.5% | 11.9% | 0.7% | 5.6% | 0.38 |
| Locked DRL design, ensemble + band | 19.9% | 15.8% | −10.0% | 7.4% | −8.7% | 10.0% | 0.7% | 5.0% | 0.36 |

| Seed | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Chained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 15.1% | 19.9% | −19.2% | 11.7% | 31.2% | 9.2% | −1.5% | 1.758 |
| 43 | 15.3% | 21.6% | −11.9% | 13.5% | 16.1% | 0.8% | −2.5% | 1.596 |
| 44 | 27.9% | 19.7% | −9.8% | 15.2% | −14.9% | 13.1% | −1.1% | 1.515 |
| 45 (new) | 16.7% | 24.6% | −8.2% | 17.6% | −10.6% | 9.0% | −4.7% | 1.458 |
| 46 (new) | 15.4% | 17.3% | −7.5% | 14.2% | 15.1% | 12.8% | −4.1% | 1.778 |

Chained, 1 baht became 1.62 on average across the seeds (1.46–1.78), against 1.55 for the ETF and 1.41 for equal weight.

## Trading and forecast skill

- **Trading:** it replaces most of its ten holdings each month: turnover is 15.8 times capital a year, and costs take 3.5 points a year. Before costs it made 11.4% a year, against 6.0% for equal weight. Its daily returns correlate 0.83 with equal weight's (the DRL designs: 0.99–1.00).
- **Forecast skill is weak.** The mean information coefficient (the rank correlation between forecasts and realized 21-session returns on the validation decisions) is 0.04, positive in 22 of 35 fits. By year it runs from −0.04 (2021) to 0.11 (2020).
- **Deflated Sharpe ratio,** counting the 41 designs tried on these years: 0.16, against 0.12 for equal weight.

## Reading the result

- **For RQ1:** no DRL design beats this benchmark, and this benchmark beats nothing significantly. Its higher mean comes from concentrated bets whose outcome depends on the seed, mostly in one year, and from a slightly positive forecast skill that its costs nearly use up.
- **Five seeds instead of three changed the numbers little:** −0.2 points a year in the mean and +0.8 points in the decision-7 score. The conclusions of 2026-11-11 stand.

## Files and commands

- `~/drl_runs/pit_lstm_forecast_5seeds_20261202/`: the 35 fits, curves, `forecaster_fits.csv`, diagnostics and receipt.
- `~/drl_runs/pit_lstm_forecast_combined_5seeds_20261202/`: summary, fold returns, significance, figure and `decision7/`.
- `~/drl_runs/logs_forecast_20261202/`: logs.
- `config/forecast_5seeds_candidates_20261202.yaml`: decision-7 inputs.

```bash
R=~/drl_runs; T=pit_lstm_forecast_top10_monthly; V=pit_plan_weekly_lstm_shared_cashcap
F=$R/pit_lstm_forecast_5seeds_20261202; O=$R/pit_lstm_forecast_combined_5seeds_20261202
python -m scripts.pit_lstm_forecast_baseline --config config/pit_walk_forward_experiment.yaml \
  --run-dir $F --years 2016 2017 2018 2019 2020 2021 2022 --seeds 42 43 44 45 46
python -m scripts.aggregate_walk_forward_reward --run-dir $F \
  --extra-run-dirs $R/pit_heuristic_baselines_20261110 $R/pit_walk_forward_20261107 \
    $R/pit_walk_forward_cash_cap_100k_5seeds_20261125 $R/pit_cash_cap_ensemble_100k_5seeds_20261125 $R/pit_src_all_sector_ensemble_20261129 \
  --variants $T $V --seeds 42 43 44 45 46 --n-trials 41 --output-dir $O \
  --drop hindsight_set50_equal_weight_monthly starter5_equal_weight_monthly \
  --references pit_equal_weight_monthly $T ${V}_ensemble_band $V pit_ridge_forecast_top10_monthly
python -m scripts.walk_forward_agent_diagnostics --run-dir $F --variant $T --rebalance-every 21 --prefix diagnostics
python -m scripts.rank_final_candidates --candidates config/forecast_5seeds_candidates_20261202.yaml --base $R --output-dir $O/decision7
```
