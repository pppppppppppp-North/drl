# Project Progress Checklist

Last updated: 2026-12-18

Use this file as the single running checklist for what has been completed and what remains. Update it whenever code, data, HPC jobs, results, or report artifacts change.

## Status Legend

- `[x]` Done and verified
- `[~]` Started or partially complete
- `[ ]` Not started
- `[!]` Blocked or needs attention

## Final-Design Decision And Test-Year Gate (M6–M8) — 2026-11-25

Packet: [`docs/final_design_decision_20261125.md`](docs/final_design_decision_20261125.md). Both locks approved on 2026-11-25 and both test stages run once (below); the sealed holdout is unread.

- `[x]` **Ranking by the decision-7 default rule** (`scripts/rank_final_candidates.py`, `config/final_candidates_20261125.yaml`, 7 tests): every walk-forward design and baseline, scored by the median over validation years of the annualized excess log return over active equal weight. No DRL design scores above zero in either universe, so the rule as written selects equal weight. The best DRL designs are the cash-capped point-in-time ensemble with the band (−0.01 points a year) and five-stock A2C at 300k (−0.16).
- `[x]` **Run-once gate for the test years** (`scripts/run_final_test_evaluation.py`, 17 tests). It refuses a draft or uncommitted lock, a changed config, uncommitted code, a test end in 2025, or a second run of a stage. It writes receipts and `results/FINAL_TEST_LEDGER.jsonl`. Two draft locks: `config/final_test_protocol_pit.yaml` (headline) and `config/final_test_protocol_five_stock.yaml` (secondary).
- `[x]` **Five seeds for the 100k designs** (local, three workers, 2026-11-25 15:33–18:13; validation years only). The pool `slurm/pools/local_20261125.tasks` ran 29 tasks with no failures:
  - seeds 45 and 46 of `pit_plan_weekly_lstm_shared` and of five-stock `algo_a2c` at 100k (28 models; about 29 minutes per point-in-time model);
  - a rerun of fold 2016 seed 42 at 100k, which matched the 2026-11-10 model exactly on every session.

  Outputs: `~/drl_runs/pit_walk_forward_shared_100k_s4546_20261125/`, `pit_replication_100k_20261125/`, `algorithm_comparison_a2c_100k_s4546_20261125/`. The `*_100k_5seeds_20261125/` folders link all five seeds.
  - **Analysis:** the 5-seed 100k ensemble with the band (`pit_seed_ensemble_100k_5seeds_20261125/`; replays matched to 2 × 10⁻¹⁶) made 5.2% a year, Sharpe 0.38, level with equal weight. The 100k single models made 4.5% a year, narrowly but significantly worse than equal weight (Sharpe −0.04, −0.10 to −0.0005). A2C at 100k made 7.5%. The 300k-vs-100k differences stay non-significant: +0.06 for the single models, +0.10 for the ensemble, +0.04 for A2C. The decision-7 ranking's choices did not change (`~/drl_runs/final_candidate_ranking_20261125/`).
  - **Corrections in the reports:** five-stock PPO at 100k made 7.6% a year, not 7.7% (18 places since 2026-11-06). The 300k report also had A2C's seed spread 5.8 (not 5.9), PPO's 4.1 (not 4.2), A2C's chained value 1.64 (not 1.65), and the 300k ensemble's Sharpe ratio 0.47 (not 0.48).
- `[x]` **Designs approved (2026-11-25):** both locks were approved as recommended, together and before either ran, by Nathawat Youngyim in chat ("Approve both locks"). Only that name is recorded; the co-author and the advisor have not signed the locks.
- `[x]` **Test years, run once (2026-11-25):** both stages ran through `scripts/run_final_test_evaluation.py` at commit `bc223bb`, with 3 local workers: point-in-time 19:50–20:49 (6 models), five-stock 20:48–21:09 (10 models). Both are in `results/FINAL_TEST_LEDGER.jsonl`. Report: [`docs/final_test_results_20261125.md`](docs/final_test_results_20261125.md).
  - **Point-in-time (headline):** the DRL design beat equal weight in both years (−11.4% against −13.5% in 2023, −6.7% against −7.6% in 2024), not significantly. It lost to the SET50 ETF (−9.1%, +8.2%). Two years chained: 0.827, against 0.799 for equal weight and 0.984 for the ETF.
  - **Five-stock (secondary):** A2C 300k −1.9% and +4.4% (two years 1.026), against equal weight −3.6% and +10.1% (1.061) and the ETF (0.984). Neither difference is significant, and the seeds' two-year results ranged from 0.943 to 1.152.
  - **Data problem found after the run:** Yahoo's 2024 prices have stale zero-volume rows on real trading days (17.5% of stock rows; every SET50 member; the ETF). The test calendars dropped 43 (point-in-time) and 39 (five-stock) 2024 sessions. Training and 2023 are unaffected. The locked results stand. A sensitivity check with corrected 2024 prices needs a download and its own approved lock.
- `[x]` **Chapter inserted into the main report (2026-11-26, approved in chat: "Insert the chapter").** `kvis_final_research_report.tex` now inputs the chapter as Chapter 4 (before DISCUSSION) and has its four references. The abstract gains one paragraph on the extension, the research questions a fourth question, and the scope, discussion and conclusion short paragraphs pointing to it; the pilot text is unchanged apart from "The study covers" becoming "The pilot covers" and the abstract's last paragraph naming the pilot. `output/kvis_report/Report.pdf` is rebuilt: 56 pages, no undefined references or overfull lines.
  - **Abstract trimmed back to one page (2026-11-26, approved in chat: "Yes, trim it").** The four paragraphs became three: the pilot and HPC results in one, the extension in one, and a shorter closing. The pilot's numbers are rounded (ratios 0.405, -0.434 and -0.440; 353 and 83 samples per second; 601 and 8,738 MiB; 33 minutes; 49.94% kept) and the byte counts, the 968 trading dates, the exact smoke time and the manifest detail were dropped; the body keeps every exact figure. The keyword "survivorship bias" was dropped so the keywords fit on two lines.
- `[x]` **Beamer deck updated with the extension (2026-11-27).** 17 new slides in `docs/report_drafts/beamer_extension_20261127.tex`, input into `final_project_beamer_100_pages.tex` after the pilot's results, with two figures (point-in-time chained value, sealed holdout). The status, caveat, archive, GitHub, explain-the-result, next-step, takeaway and what-to-say slides now describe the final state; the pilot slides are unchanged. Rebuilt with `latexmk -pdf`: 126 slides, no errors or overfull boxes. Posters, team photo and member paragraphs still pending.
- `[x]` **Summary documents brought up to date (2026-11-27).** `docs/research_question_answers_20261111.md` (RQ2, RQ3 and RQ6 answers, a capped five-seed source table, job 4528 and the retrain, the encoder check), `docs/title_check_draft_20261110.md` (multi-source row, unseen years, what remains before submission) and `docs/final_methodology_results.md` (a section on the checks after the holdout) now include the test years, the holdout and the 2026-11-27 checks. No new runs.
- `[x]` **Report chapter: checks after the holdout added (2026-11-27, approved in chat: "Yes, add both").** A new section, "Checks After the Holdout" (`sec:post-checks`), with one table (the locked design, the perceptron encoder and the four input sets, single models and ensembles, against the locked design) and the ensembles' figure. It covers the encoder check ([report](docs/architecture_ablation_20261127.md)), the data-source arms and the BistKA retrain ([report](docs/source_ablation_20261127.md)). The interpretation, two limitations (macro data; selection on validation years) and the reward-designs section label were updated; in the main report, one sentence each in the summary of findings, the scientific conclusion (reproducibility across machines) and the pilot's narrow-deterministic-test limitation. `output/kvis_report/Report.pdf` rebuilt at 60 pages, with no undefined references or overfull lines; the abstract is unchanged.
- `[x]` **Report chapter: sealed holdout added (2026-11-26).** A new section, "Single Evaluation on the Sealed Holdout" (table and figure), plus the opening, interpretation and limitations. The test build is 55 pages, with no undefined references or overfull lines; the test and holdout floats now use `[htbp]`, so no page is left half empty.
- `[x]` **Report chapter updated (2026-11-26):** the training-budget section has the cash-capped design at 100k and 300k (five seeds each; table rows, one paragraph, and the second job's compute). The test build is 54 pages, with no undefined references or overfull lines.
- `[x]` **Report chapter updated (2026-11-25):** a new section, "Single Evaluation on the Test Years", gives the selection rule, both locked results (table and figure) and the 2024 data problem. The opening, interpretation and limitations no longer say the test years are unread. The full report test-builds at 53 pages with no undefined references or overfull lines.
- `[x]` **Holdout stage:** check the holdout for the same stale rows inside the approved holdout stage, before any model is evaluated on it. *Done 2026-11-26 inside both stages: 0.2–1.7% of rows, against 17.5% in 2024 ([results](docs/holdout_results_20261126.md#stale-prices-from-2025-on)).*
- `[x]` **Holdout stages run 2026-11-26** ([results](docs/holdout_results_20261126.md)). Both locks were approved as drafted in chat by Nathawat Youngyim, who chose to record only that name (commit `83c9fd1`).
  - `[x]` **Five-stock (secondary), run once 14:43–15:02:** A2C at 300k made +0.7% in 2025 and +14.3% in 2026 to 4 November; one baht became 1.153, against 1.281 for equal weight and 1.214 for the ETF. Sharpe difference against equal weight −0.35 (−0.80 to +0.12), not significant.
  - `[x]` **Point-in-time (headline), run 15:12–16:19 after one approved retry.** The first attempt (14:42) stopped at loading before any training: GULF.BK and TIDLOR.BK were in both sealed stock files. It is recorded in the ledger as `failed_before_training` (`results/holdout_point_in_time_attempt1_failed/`); the fix is `901138a`; the retry was approved in chat ("Yes, retry it") and its lock (`retry_of`) committed as `5c3d961`. Result: the locked design matched equal weight in 2025 (−8.8% each) and trailed it in 2026 to 4 November (+23.7% against +29.7%), holding up to its 20% cash cap; chained 1.128 against 1.183 (equal weight) and 1.214 (ETF). Sharpe shortfall against equal weight −0.12 (−0.23 to −0.01), significant; against the ETF −0.27 (−1.04 to +0.55), not significant.
  - Stale rows from 2025 on are rare: 0.3% (five stocks), 0.5% and 1.7% (point-in-time stock files), 0.2% (ETF), against 17.5% in 2024.
- `[x]` **Holdout stage, wiring built 2026-11-26** ([note](docs/holdout_stage_20261126.md)): `scripts/run_holdout_evaluation.py` opens the sealed files only under an approved holdout lock, after the matching test stage, continues each development file inside the output folder, counts stale rows (`src/data/stale_rows.py`) before any training, and runs the 2025 and 2026 folds, the ensemble and the statistics as the test stage did. Two draft locks wait for the authors' decisions (membership after 2024, a stale-row stop rule, the five-stock stage, signatures). 21 + 2 new tests; the real holdout was not opened. Earlier: the seal-checking loader (`src/data/sealed_holdout.py`, 9 tests). For the point-in-time design it also needs the 2025–2026 SET50 lists (a download that needs approval), or the December 2024 membership held fixed.

## BistKA Reconnection, Code Copy And Test Jobs — 2026-11-22

Details: [`hpc/hpc_sync_status.md`](hpc/hpc_sync_status.md). Both jobs were submitted with the operator's explicit approval ("Yes, run tests").

- `[x]` **Connection.** The user signed in with the password once; later commands reused that SSH session. Read-only state: idle cluster; project `25sfcs03` 9,978.72 of 10,000 SHr left (expires 2027-02-28); quota home 23.66 of 50 GB, project 36.64 of 300 GB.
- `[x]` **Code copy.** Commit `5c4ac24` without `data/holdout_sealed/`, plus the untracked inputs under `data/raw/extended/`, in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122` (788 files, 25 MB; every SHA-256 matched; `COPY_MANIFEST.sha256`, `COPY_RECEIPT.json`). The July deployment is unchanged.
- `[x]` **Job `4406`** (`slurm/test_suite_cpu.sbatch`, `compute-devel`, 2 CPUs, 58 s, COMPLETED): pytest stopped at collection, because `scipy` and `pdfplumber` are not in the cluster environment. No test ran.
- `[x]` **Job `4407`** (same script with `--continue-on-collection-errors`, 2 min 46 s, COMPLETED): 573 passed, 60 failed, 1 skipped, 2 collection errors, in Python 3.12 with pandas 3.0.3 and SB3 2.8.0. The two jobs used 0.14 SHr.
  - **Same as the Mac:** 54 of the failures are the V3-campaign tests that also fail locally.
  - **BistKA only:** five V2 deployment and fetch-tool tests refuse to run outside the July project root, as designed; one LSTM-forecast benchmark test needs `scipy` for pandas' Spearman correlation. The two collection errors are `scipy` (heuristic benchmarks) and `pdfplumber` (constituent-list PDFs).
  - **Training code:** every test of the environments, the point-in-time walk-forward, the shared-weight actor, the seed ensemble, the cash cap and the attribution passed.
- `[x]` **scipy installed** into `/lustrefs/project/25sfcs03/envs/drl_env` with approval: `scipy==1.17.1`, the Mac's version, and no other package changed (`pip check` clean; package lists before and after kept in `logs/` of the new folder). `pdfplumber` is still missing (constituent-list ingestion only).
- `[x]` **Job `4408`** (operator-approved; `slurm/test_suite_cpu.sbatch` with `TESTS` set to the two files that needed scipy, `compute-devel`, 38 s, COMPLETED): `tests/test_pit_heuristic_baselines.py` and `tests/test_pit_lstm_forecast_baseline.py`, 8 of 8 passed, as on the Mac. Project balance 9,978.57 SHr.
- `[x]` **One-job pool for BistKA:** `scripts/run_task_pool.sh` and `slurm/walk_forward_pool.sbatch` run a mixed task list in one job, one worker per CPU, after a smoke stage; a task counts as done only when its trained policy's validation curve exists. Tested locally, including the failure path.
- `[x]` **Job `4409`, training pool (submitted 2026-11-22 21:00 with the operator's explicit approval, "Submit it"; COMPLETED 2026-11-25 05:02).** One job instead of about 210 array elements, as the operator asked: `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261122.tasks`, `compute-long`, 32 CPUs on `bistka-compute-01`, 128 GB, 3-day limit. 210 tasks, each 300k timesteps, seeds 42–46, folds 2016–2022: SAC, TD3, DDPG and A2C (`config/algorithm_comparison_experiment.yaml`) and PPO `plan_main_weekly_lstm` (`config/long_term_reward_experiment.yaml`) on the five starter stocks (RQ4), and the shared-weight point-in-time design `pit_plan_weekly_lstm_shared` (`config/pit_walk_forward_experiment.yaml`). Estimate: 12–13 hours and about 420 SHr. The smoke stage (one 3,000-step task per setup) passed for all six setups by 21:03; the pool started at 21:02:52. Outputs: `results/algorithm_comparison_bistka_20261122/`, `results/walk_forward_reward_bistka_20261122/` and `results/pit_walk_forward_bistka_20261122/` in the BistKA folder.
  - **Revised 2026-11-23:** no task had finished after 13 hours. Measured with `hpc/buffer_rate.py`, each SAC worker runs at about 5.1 steps per second (two workers share each physical core), so a SAC task takes about 17 hours. The first 32 SAC tasks finish at about 14:00 on 2026-11-23. The pool is projected to end 67–86 hours after it started, against the 72-hour limit, for about 3,000–3,200 SHr in all (billing 44 SHr per hour because of the 128 GB request). If it hits the limit, a follow-up job finishes the remaining point-in-time tasks. About 9,350 SHr were left at 12:00.
  - **Progress 2026-11-23 16:20:** the first 32 SAC tasks finished between 14:03 and 14:33, each in 61,236–62,140 s (about 17 hours), with no failures. The last 3 SAC tasks and 29 TD3 tasks are running; TD3 runs at about 8.4 steps per second, so a TD3 task takes about 10 hours. Re-projected end: 54–73 hours after the start (2026-11-25 about 03:00 to past the limit at 21:00), for about 2,400–3,200 SHr, depending on the point-in-time task's time (8.5–18 hours assumed). It is inside the limit unless that task takes more than about 17 hours; the first point-in-time tasks start around 10:00 on 2026-11-24.
  - **Progress 2026-11-24 18:40:** 93 of 210 tasks done (35 SAC, 35 TD3, 23 DDPG), no failures. DDPG takes about 13.4 hours a task (12.9–13.7 h, 23 tasks), slower than TD3. The 20 point-in-time tasks started 14:18–14:57; the last 12 DDPG tasks run until about 03:30 on 2026-11-25. The point-in-time tasks' speed was measured with the new `hpc/rollout_period.py`, which reads only the processes' memory maps: one PPO iteration (128 steps and 20 minibatch updates) takes 11.0–13.3 s in each of the 20 tasks, so a 300k-step task trains for 7.2–8.7 hours. The first ones finish about 22:30–23:00. Re-projected end: about 07:00–10:00 on 2026-11-25, 11–14 hours before the limit, for about 2,550–2,700 SHr in all (PPO and A2C times are still estimates). No follow-up job is needed.
  - **Completed 2026-11-25 05:02:28** after 56.0 hours (2-08:01:44), 16 hours inside the limit: 210 of 210 tasks done, none failed, empty error log. Mean training time per task (`timing.csv`): SAC 17.2 h, DDPG 13.9 h, TD3 10.7 h, point-in-time 7.5 h, PPO `plan_main_weekly_lstm` 1.1 h, A2C 0.4 h; 1,776 task-hours in all. Cost about 2,465 SHr (56.0 h × 44); the project QOS has used 2,487 of 10,000 SHr, so about 7,513 are left. Peak memory 49 GB of the 128 GB requested.
  - **Copied to the Mac:** `~/drl_runs/algorithm_comparison_bistka_20261122/` (140 tasks), `~/drl_runs/walk_forward_reward_bistka_20261122/` (35) and `~/drl_runs/pit_walk_forward_bistka_20261122/` (35), without model zips and pickles (these stay on BistKA). 2,065 files; `rsync --checksum` finds no difference from BistKA. Every task has its `timing.csv` at 300,000 steps and its validation metrics, curves and significance tests. Only validation years (2016–2022) were evaluated; no test year was read.
  - `[x]` **Analysed 2026-11-25** ([report](docs/bistka_300k_results_20261125.md)). The 35 point-in-time models (16 MB) were also copied, for the seed ensemble; they replay on the Mac to within 6 × 10⁻⁹ of BistKA's curves.
    - **Five stocks, RQ4:** A2C 8.7% a year, PPO 4.4%, SAC 0.3%, TD3 −0.9%, DDPG −1.4%; ETF 7.1%, equal weight 10.1%. The off-policy algorithms turned over about 30 times their capital a year (about 6 points a year in costs). TD3 and DDPG are significantly worse than the ETF, equal weight and PPO, and SAC than equal weight. A2C is not significantly different from PPO or the benchmarks. Deflated Sharpe at 14 designs: A2C 0.35, PPO 0.23.
    - **Training budget:** PPO fell from 7.6% (100k) to 4.4% (300k) on the same seeds, a significant Sharpe drop (−0.16, −0.33 to −0.01), as its cash rose from 20% to 39%.
    - **Point-in-time:** 3.2% a year (single models) and 3.9% (seed ensemble with the band), against 4.6% and 5.5% at 100k. 17 of the 35 models held 45–98% cash all year. The ensemble's drawdown fell (−7.0% against −11.3%) and its Sharpe ratio rose slightly (0.47 against 0.42; not significant; corrected from 0.48, and 0.38 with five seeds at 100k), level with the ETF (0.50). Deflated Sharpe at 21 designs: 0.25.
    - **Code:** `scripts/aggregate_walk_forward_reward.py` gained `--rename <run dir>:<old>=<new>`, so two runs of one variant can be compared (`tests/test_aggregate_walk_forward_reward.py`, 4 tests).
    - **Docs updated:** `docs/research_question_answers_20261111.md` (RQ1, RQ4, RQ5, RQ6), `docs/algorithm_comparison_20261107.md`, `docs/pit_walk_forward_20261107.md`, `IMPROVEMENT_MILESTONES.md` (M6 training budget, RQ1/RQ4 and RQ6 done).
  - `[x]` **Final design and training budget chosen (2026-11-25), checked 2026-11-26.** The authors approved the two locks; the test years were evaluated once (section above). The locked point-in-time design (cash capped, 100k, seed ensemble with the band) holds with five seeds, and 300k did not beat 100k for it ([report](docs/cash_cap_5seeds_300k_20261126.md)). The sealed holdout is still to do (Holdout stage, above).
- `[x]` **Job `4411`, helper pool (operator-approved, "Submit helper job"; cancelled before it started).** Meant to work the task list backwards beside job 4409 (`slurm/pools/bistka_20261122_reverse.tasks`, new `KEEP_LOCKS=1` option of `slurm/walk_forward_pool.sbatch`, 32 CPUs, 96 GB). It stayed pending with `QOSGrpCpuLimit`: the project QOS allows 32 CPUs at once and job 4409 holds them all. Cancelled after one minute; it never ran and cost nothing. A helper job can only help when the project has CPUs to spare.
- `[x]` **Job `4518`, the locked design at 300k (submitted 2026-11-25 22:09 with the operator's explicit request, "submit another hpc run before I go to sleep, submit one job only").** One job, `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261125.tasks`, `compute-long`, 32 CPUs on `bistka-compute-01`, 80 GB, 2-day limit, in the unchanged BistKA copy `drl_thai_stock_20261122` (the runner, environment, panel and config hashes match the clone). 35 tasks: the locked point-in-time design `pit_plan_weekly_lstm_shared_cashcap` at 300k timesteps, seeds 42–46, folds 2016–2022, validation years only. It asks whether longer training helps once the 20% cash cap blocks the drift to cash that the uncapped design showed at 300k. Estimate: 7.5 hours a task, so about 11–15 hours (32 tasks, then 3), billed at 40 SHr an hour: about 440–600 SHr of the 7,513 left. Output: `results/pit_walk_forward_cash_cap_bistka_20261125/` in the BistKA folder. The smoke stage passed at 22:11 and 32 tasks started at once. Locally, seeds 45–46 of the same design at 100k (`slurm/pools/local_20261125b.tasks`, 14 tasks, 3 workers) run at the same time into `~/drl_runs/pit_walk_forward_cash_cap_100k_s4546_20261125/`, so both budgets have five seeds.
  - `[x]` **Local seeds 45–46 at 100k, done 2026-11-26 00:23** ([report](docs/cash_cap_5seeds_300k_20261126.md)). 14 models, no errors; every model replays its curve to within 2.2 × 10⁻¹⁶. With five seeds the capped ensemble with the band still makes 5.0% a year (Sharpe 0.36, 1 baht became 1.36), the same as with the three locked seeds (Sharpe difference −0.004, −0.023 to +0.015). Its decision-7 score moved from −0.01 to −0.16 points a year, still the best DRL design at 100k (uncapped ensemble −0.78) and still below zero, so the rule's fallback is unchanged. At 100k the cap barely binds (cash 5% with it, 7% without). Validation years only; the locked design and the test results are unchanged. Decision-7 inputs: `config/cash_cap_5seeds_candidates_20261126.yaml`.
  - `[x]` **Job `4518` finished and analysed 2026-11-26** ([report](docs/cash_cap_5seeds_300k_20261126.md)). Completed at 09:23 after 11.2 hours, no errors, 450 SHr (7,064 left). Curves and the 35 model files copied (checksums match; replay gap 1.0 × 10⁻⁸). With the cap, average cash was 8.7% at 300k (41% without it), but 10 of 35 models sat near the 20% cap (3 at 100k). More training did not help: the capped ensemble made 4.9% a year at 300k against 5.0% at 100k (Sharpe 0.35 against 0.36, difference −0.004, −0.044 to +0.041), and its decision-7 score fell from −0.16 to −0.64. 100k is enough for this design; the lock and the test results are unchanged. Also fixed: the chained-equity figure silently dropped a sixth design (`scripts/aggregate_walk_forward_reward.py`, 2 new tests); no earlier figure was affected. Corrected the 100k section's "1 baht became" for single models (seed mean 1.32, not one seed's 1.33 and 1.29).
- `[x]` **Architecture ablation of the locked design, local (2026-11-26 23:16 to 2026-11-27 00:16, three workers, beside job 4528; milestone M5 exit criterion; [report](docs/architecture_ablation_20261127.md)).** New option `temporal_encoder: mlp` in `src/models/feature_extractors.py` replaces the per-member and market LSTMs with two-layer MLPs over the flattened 30-session window (shared weights, same embedding size); `lstm` stays the default and builds the same modules, and a 1,024-step run of the locked design gave byte-identical curves and holdings before and after the change. `config/pit_architecture_ablation_cashcap.yaml` has one arm, `pit_cashcap_arch_mlp`, that differs from the locked variant only in the encoder (`tests/test_pit_architecture_ablation_config.py`; 5 new extractor and actor tests). Pool `slurm/pools/local_20261126.tasks`: 35 tasks at 100k, seeds 42–46, folds 2016–2022, validation years only, into `~/drl_runs/pit_walk_forward_arch_mlp_cashcap_20261126/`. The MLP encoder trains about six times faster than the LSTM (4,096 steps in 11 s), so the pool should take about an hour.
  - **Result (validation years only):** no measurable difference. Single models 4.4% a year with the MLP against 4.6% with the LSTM (Sharpe difference −0.006, −0.040 to +0.022); seed ensembles with the band 5.1% against 5.0% (+0.012, −0.027 to +0.043). Both single-model arms trail equal weight significantly (MLP −0.055, LSTM −0.049); neither ensemble does. The MLP trades 5.4× a year after entry (LSTM 3.3×) and trains in about 290 s a model against 1,960 s. Decision-7: all four below zero, the locked LSTM ensemble best (−0.16 points a year; MLP ensemble −0.29). The locked design and its results are unchanged.
  - **One rerun:** fold 2021 seed 43 wrote every file but its process exited non-zero, so the pool marked it `FAILED`; set aside in `~/drl_runs/arch_mlp_aside_20261127/` and retrained, and the rerun is byte-identical (`scripts/compare_model_runs.py`).
- `[x]` **Job `4528`, source ablation on the locked design (submitted 2026-11-26 23:11 with the operator's explicit request, "continue the main progress, submit one job overnight"; finished 2026-11-27 13:12; [report](docs/source_ablation_20261127.md)).** One job, `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261126.tasks`, `compute-long`, 32 CPUs on `bistka-compute-01`, 80 GB, 2-day limit, job name `drl_pool_src`, in `drl_thai_stock_20261122`. Before submission three files were copied (`config/pit_source_ablation_cashcap.yaml`, the pool file, and `scripts/run_pit_walk_forward.py`, whose only change since the November copy is the holdout stage's optional `data.end`; the old file is kept in `logs/replaced_20261126/`), and 21 training files and inputs matched commit `f1f440a` by SHA-256. 147 tasks at 100k timesteps, validation years 2016–2022 only:
  - four arms of `config/pit_source_ablation_cashcap.yaml` that change only the market-level inputs of the locked cash-capped design: stock technical inputs only; + BOT policy rate; + macro proxies; + both (the last three beside the SET50 ETF inputs), seeds 42–46 (140 tasks; `tests/test_pit_source_ablation_config.py` checks that nothing else differs from the locked variant);
  - seven tasks retraining the locked design with seed 42 on every fold, to compare BistKA's models with the Mac's (`~/drl_runs/pit_walk_forward_cash_cap_20261119/`).
  - **Why:** RQ2/RQ3 ("multi-source data"). The earlier policy-rate and macro arms used the uncapped design with three seeds; the technical-only and all-sources arms are new. Every test and holdout result was already used once, so these arms inform the discussion of the sources and cannot change the locked design or its results.
  - **Estimate:** about 3 hours a task with 32 at once (job 4518 took 8.9 hours a task at 300k), so about 14–15 hours, ending around 14:00 on 2026-11-27, billed at 40 SHr an hour: about 560–600 SHr of the 7,064 left. Local smoke of the four arms at 1,024 steps passed (observation sizes 18,051, 33,051, 37,551 and 45,051, against 25,551 for the locked design). Outputs: `results/pit_source_ablation_cashcap_bistka_20261126/` and `results/pit_cash_cap_100k_replication_bistka_20261126/` in the BistKA folder.
  - **Run:** `COMPLETED`, exit 0, 14 h 01 min (23:11:37 to 13:12:37), peak memory about 40 GiB; all 147 tasks finished, none `FAILED`, `pool_4528.err` empty. Cost 561 SHr; 209,818 of 600,000 billing minutes used, about 6,503 SHr left. The control-master session dropped at 07:22 (the job did not need it); the user signed in again at about 16:10. Both result folders were copied to `~/drl_runs/` with their models, and the SHA-256 of all 1,470 files matched BistKA's.
  - **Result (validation years only):** no source helps measurably. Against technical inputs only, in the same BistKA run, the single models' Sharpe differences are +0.009 for the policy rate, −0.011 for the macro proxies and +0.019 for all sources; the locked design's ETF inputs add +0.001. None is significant. The all-sources ensemble with the band made 5.5% a year (Sharpe 0.41), level with equal weight (5.6%, 0.38) and significantly above the locked ensemble (+0.051, +0.002 to +0.089), but not significantly above the technical-only ensemble from the same run (+0.038, −0.023 to +0.085); its lead comes from holding more cash (12 of 35 models above 15%), mostly in 2020. The policy-rate shortfall of 2026-11-11 (no cap, three seeds) is gone under the cap. Decision-7: all ten designs below zero; the locked ensemble is still the best (−0.16 points a year). The locked design and its results are unchanged.
  - **Cross-platform retrain:** the locked design with seed 42 made 4.8% a year on BistKA (Sharpe 0.347) against 5.0% on the Mac (0.351). The trained weights differ from the first update (not byte-identical), but the gap (0.6 points a fold) is about half the gap between two seeds (1.1). The Mac replays BistKA's models to within 4 × 10⁻⁸.
  - **Analysis code:** `scripts/aggregate_walk_forward_reward.py` now has twelve figure colours (the run has ten learned designs); `config/source_ablation_candidates_20261127.yaml` holds the decision-7 inputs.
  - **Correction found on the way:** `docs/architecture_ablation_20261127.md` gave the single models' chained values from seed 46's curve instead of the seed mean (MLP 1.305 and LSTM 1.332; corrected to 1.308 and 1.319). Earlier reports quote the seed means and are unaffected.
- `[x]` **Job `4609`, leave-one-source-out on the locked design (submitted 2026-11-28 09:14 with the operator's explicit request, "continue the main progress, submit one job"; finished 2026-11-29 03:43; [report](docs/source_loo_20261129.md), [HPC record](hpc/hpc_sync_status.md)).** One job, `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261128.tasks`, `compute-long`, 32 CPUs on `bistka-compute-01`, 80 GB, 2-day limit, job name `drl_pool_loo`, in `drl_thai_stock_20261122`.
  - **Tasks:** 175 at 100k timesteps, seeds 42–46, folds 2016–2022, validation years only. Five arms of `config/pit_source_loo_cashcap.yaml` (`tests/test_pit_source_loo_config.py`): all five sources, and all but the ETF, the policy rate, the macro proxies or the technical indicators. With job 4528's all-sources arm (all but the sector), this completes the leave-one-source-out of M6 on one platform.
  - **Before submission:** six files were copied, with the three replaced files kept in `logs/replaced_20261128/`. The SHA-256 of all 44 files the job uses matched commit `1bf4b28`. The default LSTM path of the copied model code is bit-identical to job 4528's.
  - **Estimate:** 17–19 hours, about 700–760 SHr of about 6,503 left.
  - **Run:** `COMPLETED`, exit 0, 18 h 29 min, peak memory about 42 GiB; all 175 tasks finished, none `FAILED`, `pool_4609.err` empty. Cost 739 SHr; 254,166 of 600,000 billing minutes used, about 5,764 SHr left. The result folder was copied to `~/drl_runs/` with its models, and the SHA-256 of all 1,750 files matched BistKA's. Every model replayed its curve on the Mac to within 2.5 × 10⁻⁸.
  - **Result (validation years only):** no source is needed. Against the all-sources arm, leaving one source out changes the Sharpe ratio by −0.020 to +0.003 for the single models and −0.031 to +0.026 for the ensembles with the band (ETF, policy rate, macro, technical indicators, and the sector via job 4528's all-sources arm); none is significant. The all-sources ensemble made 5.1% a year (Sharpe 0.38), level with equal weight (+0.002, −0.041 to +0.046); its single models trail equal weight significantly (−0.034). Together the ETF, policy-rate and macro inputs raise cash (8.6% against 4.5–5.9% when one is left out).
  - **Attribution:** shuffling the all-sources arm's inputs moves its portfolio by 3.0% (technical), 1.4% (sector) and 0.7–0.9% (ETF, policy rate, macro); holding the technical inputs at their training mean raises the return by 0.25 points a year for 25 of 35 models.
  - **Decision-7:** the all-sources ensemble scores best of the 14 designs (−0.11 points a year), ahead of the locked ensemble (−0.16); none is above zero, so equal weight is still selected. Deflated Sharpe at 41 designs: 0.12.
  - **Outputs:** `~/drl_runs/pit_source_loo_cashcap_bistka_20261128/`, `pit_src_{all_sector,loo_etf,loo_policy,loo_macro,loo_technical}_ensemble_20261129/`, `pit_walk_forward_combined_source_loo_20261129/`, `pit_attribution_loo_20261129/`, `logs_loo_20261129/`; decision-7 inputs `config/source_loo_candidates_20261129.yaml`.
- `[x]` **Job `4732`, hyperparameter sensitivity of the locked design (submitted 2026-12-02 18:11 with the operator's explicit request, "submit one large job now"; COMPLETED 2026-12-03 17:53; [report](docs/hyperparameter_sensitivity_20261203.md); [HPC record](hpc/hpc_sync_status.md)).** One job, `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261202.tasks`, `compute-long`, 32 CPUs on `bistka-compute-01`, 80 GB, 2-day limit, job name `drl_pool_hp`, in `drl_thai_stock_20261122`.
  - **Why:** the locked design's PPO settings were never tuned. Do the negative results (RQ1) hold under other settings, does A2C behave as on five stocks (RQ4), and can BistKA run a tuning sweep (RQ6)? This is a check after the test and holdout stages, not a new selection.
  - **Tasks:** 280 at 100k timesteps, seeds 42–46, folds 2016–2022, validation years only. Eight arms of `config/pit_hyperparameter_cashcap.yaml` (`tests/test_pit_hyperparameter_config.py`): the locked design retrained on BistKA, and the locked design with A2C, learning rate 1e-4 or 1e-3, entropy coefficient 0.01, discount 0.999, GAE lambda 0.99, or 512 steps per rollout. The seven changed arms are designs 42–48 in the deflated Sharpe ratio.
  - **Before submission:** a 1,024-step smoke of all eight arms passed on the Mac, and each saved model holds its arm's setting. Three files were copied; the SHA-256 of all 44 files the job uses matched commit `9c139c5`.
  - **Estimate:** 24–27 hours, about 950–1,100 SHr of about 5,764 left.
  - **Started:** the smoke stage (8 tasks at 3,000 steps) passed in two minutes; the 280 main tasks started at 18:13 with 32 workers.
  - **Run:** `COMPLETED`, exit 0, 23 h 42 min, peak memory 32.1 GiB; all 280 tasks finished, none `FAILED`, `pool_4732.err` empty. A PPO task took about 3 hours with 32 at once, an A2C task 0.54 hours. Cost 948 SHr; 311,036 of 600,000 billing minutes used, about 4,816 SHr left. The BistKA sign-in dropped twice while the job ran (the Mac slept); the user signed in again and the job was not affected. The result folder was copied to `~/drl_runs/` with its models, and the SHA-256 of all 2,800 files matched BistKA's. Every model, A2C included, replayed its curve on the Mac to within 2.1 × 10⁻⁷.
  - **Result (validation years only):** no setting lifts the design above equal weight. Every PPO arm's ensemble with the band trails it (Sharpe −0.006 to −0.037; significantly only with the entropy bonus), and six of the eight single-model arms trail it significantly. Against the locked settings retrained in the same job, the PPO arms move the Sharpe ratio by −0.006 to +0.039. Only 512 steps per rollout survives a Holm correction over the 14 comparisons (single models +0.039, +0.021 to +0.060), and it still trails equal weight (−0.028). The BistKA retrain of the locked settings is a little behind the Mac run (−0.018 single, −0.009 ensemble), about as large as most setting changes. A2C is ahead of PPO by +0.056 (single) and +0.061 (ensemble), with intervals touching zero. Its ensemble made 5.8% a year against 5.6% for equal weight (+0.030, −0.028 to +0.092).
  - **Decision-7:** the A2C ensemble scores +0.41 points a year (ahead in 4 of 7 years), the first DRL design above zero. But its lead rests on 2020 and on one model's 2021 (seed 42: 21.1% against 11.9%, trading 25.6× its capital). Rebuilt without seed 42 it scores −0.73; without any other seed +0.30 to +0.76. Deflated Sharpe at 48 designs: 0.12, against 0.11 for equal weight. This is not a new selection: the test years and holdout are spent, and the locked design stays as recorded.
  - **Outputs:** `~/drl_runs/pit_hyperparameter_cashcap_bistka_20261202/`, `pit_hp_{locked,a2c,lr1e4,lr1e3,ent001,gamma0999,gae099,nsteps512}_ensemble_20261203/`, `pit_hp_a2c_leave_one_seed_20261203/`, `pit_walk_forward_combined_hyperparameter_20261203/`, `logs_hp_20261203/`; decision-7 inputs `config/hyperparameter_candidates_20261203.yaml`.
- `[x]` **Can the agent find a signal when there is one? (submitted 2026-12-23, done 2026-12-24; [report](docs/planted_signal_20261224.md); [plan](docs/planted_signal_plan_20261223.md); M5, M6; RQ1; validation years 2016–2022 only).** A test of the method, not a design: the fully invested agent gets one extra input that predicts returns by a known amount, because it is built from future returns (`src/features/planted_signal.py`). It separates "the inputs hold too little" from "the agent cannot learn a realistic signal".
  - **Arms:** seven (`config/pit_planted_signal.yaml`): signals of 0, 0.05, 0.10 and 0.20 with monthly decisions, 0.40 with short training, and 0.20 with weekly decisions on daily and on decision steps. 147 tasks in `slurm/pools/bistka_20261223.tasks`. The reading rule was fixed before any run. No return of these arms is an achievable performance, and the count of designs tried stays 55.
  - **BistKA: job `5106` submitted 22:39 on 2026-12-23** on the user's request ("do another experiment"), with `5107` (ensembles) and `5108` (analysis) waiting on it. Estimate 9.5–10 hours and about 350 SHr of about 4,169 left. The SHA-256 of the seven job files matched commit `36977e1`. The smoke stage passed for all seven arms, and the pool started at 22:42. Details: [`hpc/hpc_sync_status.md`](hpc/hpc_sync_status.md).
  - **Jobs:** `5106` COMPLETED 08:07 on 2026-12-24 (9 h 28 min, 147 of 147 tasks, none `FAILED`), then `5107` (55 s) and `5108` (11 min 1 s). About 343 SHr together; about 3,826 left. All 1,775 files copied to the Mac matched BistKA's SHA-256.
  - **Result (validation years only):** by the fixed rule, no arm uses its signal, not even at 0.20 or 0.40. The best arm uses 5.5% of what trading the signal directly would (10% was needed). The agents lean the right way but barely act on it.
  - **Meaning:** the near-equal weights come at least partly from the learning method, so the earlier results do not show that the inputs hold no usable signal. The plan's next step is to change the learning method first; that needs a new plan and a new go-ahead.
  - **Outputs:** `~/drl_runs/pit_planted_signal_bistka_20261223/`, `pit_planted_*_ensemble_20261223/`, `pit_planted_rules_20261223/`, `pit_walk_forward_combined_planted_signal_20261223/`, `logs_planted_20261224/`.
- `[x]` **Learning from decisions only, with less exploration noise (prepared 2026-12-22, done 2026-12-23; [report](docs/decision_steps_20261223.md); [plan](docs/decision_steps_plan_20261222.md); M5, M6; RQ1; validation years 2016–2022 only).** Four of every five samples PPO learns from are actions the environment ignores, because it steps daily and rebalances weekly. `training.decision_steps: true` makes one training step cover one decision (`src/envs/decision_period_env.py`), and `training.policy.log_std_init` sets the starting exploration noise. Both are off by default, so earlier designs are unchanged.
  - **Arms:** four fully invested arms of `config/pit_decision_steps_full.yaml`, 140 tasks in `slurm/pools/bistka_20261222.tasks`, validation years 2016–2022 only. The reading rule was fixed before any run.
  - **BistKA: job `5101` submitted 07:07 on 2026-12-23** on the user's explicit go-ahead ("Submit the job"), with `5102` (ensembles) and `5103` (analysis) waiting on it. Estimate 8–10 hours and 300–360 SHr of about 4,458 left. The SHA-256 of the nine job files matched commit `0206b89`. The smoke stage passed for all four arms, and the pool started at 07:09:47. Details: [`hpc/hpc_sync_status.md`](hpc/hpc_sync_status.md).
  - **Jobs:** `5101` COMPLETED 15:07 on 2026-12-23 (8 h 0 min, 140 of 140 tasks, none `FAILED`), then `5102` (1 min 9 s) and `5103` (4 min 56 s). About 289 SHr together; about 4,169 left. All 1,543 files copied to the Mac matched BistKA's SHA-256.
  - **Result:** no arm improves on the fully invested agent trained on daily steps (ensembles −0.002 to −0.018 in Sharpe ratio, every interval including zero; Holm p = 1). None is clearly ahead of equal weight: the best, 100,000 decisions, made 5.9% a year against 5.6% (+0.019, −0.011 to +0.048). The new ensembles follow equal weight on their own schedule to within 0.27–0.45% a year, so cleaner training did not uncover a stock-picking signal.
  - **Decision-7:** the 100,000-decision ensemble scores +0.44, the highest of any DRL design here, but its mean year (+0.29) is below the reference's (+0.32). 55 designs are now tried. This is not a new selection: the test years and holdout are spent.
  - **Outputs:** `~/drl_runs/pit_decision_steps_full_bistka_20261222/`, `pit_full_steps{,_lownoise,_20k,_monthly_20k}_ensemble_20261222/`, `pit_schedule_controls_steps_20261222/`, `pit_walk_forward_combined_decision_steps_20261222/`, `logs_steps_20261223/`.
- `[x]` **Reward against equal weight and a fully invested agent (prepared 2026-12-18, done 2026-12-22; [report](docs/relative_reward_20261218.md); M1, M6; RQ1; validation years 2016–2022 only).** The user asked for runs on Google Colab or BistKA only, nothing trained on the Mac.
  - **Code:** a new reward option, `reward.benchmark: equal_weight` (`src/envs/long_term_env.py`, `src/envs/point_in_time_env.py`; default `none`, so every earlier design is unchanged; `tests/test_pit_relative_reward_env.py`). The reward's log-return, differential-Sharpe and new-drawdown terms are computed on the return relative to an equal-weight portfolio of the tradable members, and the drawdown on the wealth relative to it.
  - **Arms** (`config/pit_relative_reward_cashcap.yaml`, `tests/test_pit_relative_reward_config.py`), each the locked design with one change, fixed before any run: the reward against equal weight; fully invested (0% cash cap instead of 20%, suggested after seeing the holdout's 2026 cash); both. Reference: `pit_cashcap_hp_locked` of job 4732.
  - **BistKA: job `5004` submitted 11:14 on 2026-12-18** (the user's "colab or hpc only", then "Signed in to both"; `--mem=48G --time=1-00:00:00 --job-name=drl_pool_rel`, `bistka-compute-01`, in `drl_thai_stock_20261122`; the SHA-256 of all 196 job files matched commit `a977f70`; the replaced environment files are in `logs/replaced_20261218/`). Its smoke stage (3 tasks at 3,000 steps) passed by 11:16 and the 105 tasks started. Ensemble job `5005` waits for it (`afterok`), and analysis job `5006` (`slurm/pit_relative_reward_analysis.sbatch`, submitted 12:35; diagnostics, summary tables with bootstrap Sharpe tests at 51 designs, decision-7 scores from `config/relative_reward_candidates_20261218.yaml`) waits for `5005`; its seven files matched commit `9d6da33`, and the replaced `scripts/aggregate_walk_forward_reward.py` is in `logs/replaced_20261218/scripts/`. Nothing runs on the Mac. `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261218.tasks`: 105 tasks at 100k timesteps, seeds 42–46, folds 2016–2022, 32 CPUs, about 10–12 hours and 400–480 SHr. Then `slurm/pit_ensemble_eval.sbatch` with `slurm/pools/ensembles_20261218.txt`: the three arms' ensembles with the band and, recomputed on BistKA, the reference arm's.
  - **Colab (2026-12-18):** a Pro runtime with 2 CPUs, 12 GB and Python 3.13 (stable-baselines3 2.9.2, torch 2.14.1, pandas 2.2.3). The notebook's upload box is out of reach of the browser tools, so the four price files went in through the Files panel and the data cell now takes them from `/content` (commit `e81fb56`); all five data files matched by SHA-256. The smoke of the three arms passed in 9 min 43 s (2 min on BistKA). The trial (two tasks at 100k, fold 2016, seed 42) started at 12:33 and was lost: the page lost its runtime at 13:17 while the browser pane was hidden, and by 22:21 Colab had ended the runtime (no active sessions; session storage gone). Colab is about five times slower than BistKA per task here, so the full arms stay on BistKA.
  - **Connection:** the Mac's link to BistKA dropped at 14:25 on 2026-12-18 (the Mac slept) and came back on 2026-12-22, when the user signed in again. The jobs were not affected.
  - **Jobs:** `5004` COMPLETED 21:09 on 2026-12-18 (9 h 56 min, 105 of 105 tasks, none `FAILED`). `5005` failed after 4 seconds: the ensemble script did not wait for its own evaluations (fixed in `ffdc6a5`), and `5006`, which depended on it, was cancelled. On 2026-12-22 `5098` (ensembles, 1 min 15 s), `5099` (analysis, 4 min 2 s) and `5100` (controls and leave-one-seed-out, `slurm/pit_relative_reward_checks.sbatch`, 3 min 10 s) all COMPLETED. About 358 SHr in all; 332,541 of 600,000 billing minutes used, about 4,458 SHr left. Every copied file matched by SHA-256.
  - **Result (validation years only):** a fully invested agent beats the locked design (Sharpe +0.034, +0.014 to +0.056, single models; +0.052, +0.026 to +0.076, ensembles; both survive Holm's correction for six comparisons). Its ensemble made 5.9% a year against 5.6% for equal weight, not a significant lead (+0.020, −0.007 to +0.054). The reward against equal weight does not clearly help and did not lower the cash share.
  - **Checks:** equal weight on the agent's own weekly schedule and band does no better than monthly equal weight (0.381 against 0.380), so the schedule does not explain the lead. No single seed carries it, but it is thin: without seed 43 the mean yearly lead is +0.01 points.
  - **Decision-7:** both fully invested ensembles score above zero (+0.22 with both changes, +0.11 alone), the first PPO designs to do so. This is not a new selection: 51 designs are now tried, and the test years and holdout are spent.
  - **Outputs:** `~/drl_runs/pit_relative_reward_cashcap_bistka_20261218/`, the four ensemble folders `pit_{rel_ew,full,rel_ew_full}_ensemble_20261218/` and `pit_hp_locked_ensemble_bistka_20261218/`, `pit_walk_forward_combined_relative_reward_20261218/`, `pit_schedule_controls_20261222/`, `pit_relative_reward_leave_one_seed_20261222/`, `pit_walk_forward_combined_relative_reward_checks_20261222/`.
- `[x]` **LSTM forecast benchmark with five seeds, local (2026-12-02, 3.4 minutes; M6; [report](docs/pit_lstm_forecast_5seeds_20261202.md)).** `scripts/pit_lstm_forecast_baseline.py` rerun with seeds 42–46 into `~/drl_runs/pit_lstm_forecast_5seeds_20261202/`, unchanged settings. Seeds 42–44 reproduced the 2026-11-11 curves exactly. Result: 7.9% a year (8.1% with three seeds), Sharpe 0.46 against 0.38 for equal weight (+0.08, −0.21 to +0.35) and 0.36 for the locked ensemble (+0.10, −0.19 to +0.37), none significant; its 2020 seeds ran from −15% to +31%, and outside 2020 it made 8.0% a year, as equal weight did. Decision-7: −1.64 points a year, below the all-sources and locked ensembles; equal weight still selected (`config/forecast_5seeds_candidates_20261202.yaml`).
- `[x]` **Price-only arm, local (2026-11-28 09:05 to 19:37, three workers; [report](docs/price_only_20261128.md)).** `config/pit_price_only_cashcap.yaml` (`tests/test_pit_price_only_config.py`), pool `slurm/pools/local_20261128_price.tasks`: the locked design with the daily return as its only input and no market inputs, 35 tasks into `~/drl_runs/pit_walk_forward_price_cashcap_20261128/`. This is the price step of the cumulative ablation that RQ2 names. Its tradable set matches the locked design's on every window, and a 1,024-step smoke matched the locked run's equal-weight and ETF curves exactly.
  - **Run:** all 35 tasks `done`, none `FAILED`; the ensemble's replays matched to 2 × 10⁻¹⁶.
  - **Result (validation years only):** the daily return alone does as well as the richer inputs. Single models 4.8% a year against 4.6% for the locked design (Sharpe +0.006, −0.013 to +0.028) and 4.5% for technical only (+0.007); ensembles with the band 5.4% against 5.0% (+0.016, −0.007 to +0.046) and 5.2% (+0.004). None is significant. The ensemble does not beat equal weight (−0.006); decision-7 scores it −0.35 points a year, behind the locked ensemble's −0.16.
  - **Attribution:** shuffling the daily returns moves the portfolio by 3.8%; holding them at their training mean (equal weighting) raises the return by 0.26 points a year, for 26 of 35 models.
  - **Outputs:** `~/drl_runs/pit_walk_forward_price_cashcap_20261128/`, `pit_src_price_ensemble_20261128/`, `pit_walk_forward_combined_price_20261128/`, `pit_attribution_price_20261128/`; decision-7 inputs `config/price_candidates_20261128.yaml`.
- `[x]` **Sector inputs for the locked design, local (2026-11-27 19:30 to 2026-11-28 04:28, three workers; milestone M4 sector item; [report](docs/sector_inputs_20261127.md)).** New module `src/features/pit_sector_context.py` (5 tests) and runner option `data.sector: true`. They give four inputs from the archive's dated SET sectors: the 5- and 20-session return relative to SET100 sector peers, the peers' 20-session return, and a peer flag. One arm, `pit_cashcap_src_sector` in `config/pit_sector_ablation_cashcap.yaml` (3 config tests), is the locked variant plus these inputs; pool `slurm/pools/local_20261127_sector.tasks`, 35 tasks, seeds 42–46, folds 2016–2022.
  - **First pool stopped:** zero-filled warm-up returns of new series entered the peer means. It ran about 15 minutes and is set aside in `~/drl_runs/sector_aborted_warmup_peers_20261127/`. A peer now counts towards a horizon only once its series is longer than the horizon (with a test).
  - **Run:** all 35 tasks `done`, none `FAILED`; the ensemble's replays matched to 2 × 10⁻¹⁶, and equal weight and the ETF match the locked run on every fold.
  - **Result (validation years only):** no measurable gain. Single models 4.5% a year against 4.6% for the locked design (Sharpe −0.005, −0.033 to +0.027); ensembles with the band 5.1% against 5.0% (+0.010, −0.020 to +0.043). Against technical only: −0.003 and −0.002. Decision-7: the sector ensemble −0.157 points a year, the locked ensemble −0.160; equal weight is still selected.
  - **Attribution:** `scripts/pit_feature_group_attribution.py` now treats `sector_` columns as their own group (1 new test). Shuffled, the sector inputs move the portfolio by 2.4%, the ETF inputs 1.5% and the technical inputs 4.1%. With the sector inputs at their training mean, the return changes by +0.06 points a year (19 of 35 models higher).
  - **Coverage table (2026-11-27):** `scripts/source_coverage_table.py` (2 tests) and [docs/source_coverage_20261127.md](docs/source_coverage_20261127.md) give each source's coverage over 2012–2022. Fundamentals, news, investor flow and CPI have none.
  - **Outputs:** `~/drl_runs/pit_walk_forward_sector_cashcap_20261127/`, `pit_src_sector_ensemble_20261127/`, `pit_walk_forward_combined_sector_20261127/`, `pit_attribution_sector_20261128/`, `source_coverage_20261127/`; decision-7 inputs `config/sector_candidates_20261127.yaml`.
  - **Merged** as PR #4 (`216ff37`) on the operator's "Yes, merge it". **Summary documents brought up to date (2026-11-28):** the title check, `docs/final_methodology_results.md` and the runbook (new section 15, the checks after the holdout). The report chapter and the Beamer deck do not yet mention the sector arm; adding it needs approval.
  - **Report chapter and deck (2026-11-28, approved in chat: "Yes, add it").** In "Checks After the Holdout" (`sec:post-checks`): a sector row for the single models and the ensembles in the table, a "Sector" paragraph (the inputs, the result, the attribution and decision-7), four questions instead of three, and 35 designs instead of 34 (also in the limitations, where the sources limitation now names the sector). The interpretation's sentence on the checks names the sector too. The table's placement is `[!ht]`, so it stays at the top of a text page. `output/kvis_report/Report.pdf` rebuilt at 61 pages, with no errors, undefined references or overfull lines; the main report's `.tex` is unchanged. In the deck, the checks slide gains the sector row and one line, and the limitations slide counts 35 designs; `final_project_beamer_100_pages.pdf` rebuilt at 126 slides, with no errors or overfull boxes.
  - **Report chapter and deck: price-only arm, leaving one source out and training settings (2026-12-03, approved in chat: "Yes, add them").** On a branch stacked on PR #5, since that PR holds the latest chapter and deck. In "Checks After the Holdout": the checks table gains the daily-return-only and all-five-sources rows for the single models and the ensembles; new tables `tab:post-loo` (leaving one source out) and `tab:post-settings` (job 4732's training settings, against the locked settings retrained in the same job); paragraphs "Price only", "Leaving one source out" and "Training settings" (including the A2C ensemble's selection-rule score of +0.41 and why it is not a new selection); figure `fig:post-settings`; seven questions and 48 designs, also in the interpretation and the limitations, where the training-settings limitation now describes the one-at-a-time sweep. `output/kvis_report/Report.pdf` rebuilt at 64 pages, with no errors, undefined references or overfull lines; the main report's `.tex` is unchanged. In the deck, the checks slide gains two rows and new lines, a new slide shows the training settings, and the compute, research-question and limitations slides are updated; `final_project_beamer_100_pages.pdf` rebuilt at 127 slides, with no errors or overfull boxes. Details of the runs are in PRs #6 and #7.

## Point-in-Time SET50 Walk-Forward (M3) — 2026-11-07, sticky slots 2026-11-09, shared-weight actor, seed ensemble and no-trade band 2026-11-10, training with the band 2026-11-11, cash cap 2026-11-19

Report: [`docs/pit_walk_forward_20261107.md`](docs/pit_walk_forward_20261107.md). Outputs (git-ignored): `results/pit_walk_forward_20261107/`, `results/pit_walk_forward_sticky_20261109/`, `results/pit_walk_forward_shared_20261110/`, `results/pit_walk_forward_combined_20261109/`, `results/pit_walk_forward_combined_20261110/`, `results/pit_seed_ensemble_20261110/`, `results/pit_seed_ensemble_combined_20261110/` and `results/pit_heuristic_baselines_20261110/`. All 63 runs were local; no HPC job was submitted.

- `[x]` **Session mask and panel.** `src/data/point_in_time_panel.py` builds the 2012–2024 SET50/SET100 session mask (revisions apply from their publication date) and the per-ticker feature panel. Between 39 and 48 SET50 members are tradable on every session.
- `[x]` **Environment.** `PointInTimeSlotEnv` (`src/envs/point_in_time_env.py`) has 50 masked slots and a one-session information lag. It forces exits on any session and uses self-financing accounting. `tests/test_point_in_time_env.py` (13 tests) and `tests/test_walk_forward_agent_diagnostics.py` (4) pass.
- `[x]` **Walk-forward.** 7 folds (2016–2022) × 3 seeds × 100k timesteps, with the plan reward, weekly decisions and the shared per-asset LSTM.
  - **Result:** the agent made **−1.1% a year** and beat the ETF in 0 of 7 years. Point-in-time equal weight made 5.6% and the SET50 ETF 7.1%.
  - **Significance:** the Sharpe difference is significantly negative against both: −0.51 (95% CI −0.87 to −0.26) against the ETF and −0.40 (−0.58 to −0.28) against equal weight.
- `[x]` **Survivorship measured.** Equal weight over the 2024 H2 SET50 names made 12.2% a year and beat the ETF in 7 of 7 years. Over each session's actual members it made 5.6%.
  - **Significance:** the Sharpe difference is +0.36 (95% CI 0.22–0.55).
  - **Ridge baseline:** the ridge forecaster's five-stock edge disappears (5.7% a year).
- `[x]` **Diagnostics.** `scripts/walk_forward_agent_diagnostics.py` finds the following.
  - **Costs:** the agent turned over its capital 28 times a year (the five-stock agent 3.9 times). Costs explain 5.3 of its 6.7-point gap to equal weight.
  - **Slot reshuffles:** members that changed slot between weekly decisions caused 79% of rebalance turnover.
- `[x]` **Sticky-slot follow-up (2026-11-09).** The variant `pit_plan_weekly_lstm_sticky` uses `universe.slot_order: sticky`, with the same 7 folds × 3 seeds × 100k timesteps.
  - **Result:** the agent made **3.7% a year** (first run −1.1%) and did better than the first run in all 7 years. It still trailed point-in-time equal weight (5.6%) and the ETF (7.1%), beating each in 1 of 7 years.
  - **Significance:** the Sharpe ratio rose by 0.29 over the first run (95% CI 0.16–0.47).
    - **Shortfalls:** −0.11 (−0.24 to −0.004) against equal weight and −0.23 (−0.52 to −0.01) against the ETF. Both are significant, but only just.
    - **Deflated Sharpe:** 0.25, counting seven designs.
  - **Diagnostics:** slot changes now cause 2% of rebalance turnover (79% before).
    - **Turnover and costs:** turnover fell from 28.2× to 9.4× a year, and the cost drag from 5.8 to 2.0 points.
    - **Remaining gap:** costs still explain 1.6 of the 1.9-point gap to equal weight. Almost all of the remaining turnover is the policy's own reweighting of members that kept their slot.
  - **Run time:** 8 h 42 min of wall time with 3 workers, including about 3.8 hours with the Mac asleep.
    - **Per run:** 29–37 minutes while awake on AC power.
    - **Earlier estimate:** 2.5–3 hours, which assumed four full-speed workers.
- `[!]` **Local memory limit.** Each worker needs about 750 MB.
  - **First run:** seven workers on the 8 GB Mac exhausted RAM and swap, and three runs were paused and resumed.
  - **Sticky run:** four workers thrashed with the usual desktop apps open; three ran at full speed.
  - **Guidance:** use three workers locally, or four with few other apps open.
- `[x]` **Shared-weight policy head (M5), built 2026-11-09, run 2026-11-10.** `SharedAssetPolicy` (`src/models/shared_asset_policy.py`, `training.policy.actor: shared_asset`) scores every member with the same weights. Features are standardized with training-year statistics shared by all members, instead of `VecNormalize`'s separate statistics for every slot.
  - **Tests:** `tests/test_shared_asset_policy.py` (10) pass.
    - **Slot order:** permuting the slots permutes the allocation and leaves the value and the log-probability unchanged. The dense head fails the same check.
    - **Rollouts:** deterministic rollouts are the same under sticky and traded-value orders.
    - **Empty slots:** they have no effect.
    - **Save and reload:** PPO trains, saves and reloads the policy.
  - **Real-data check (`scripts/check_slot_order_invariance.py`, 4,096-timestep smoke model, 2019 validation):** the two slot orders seat members differently on 242 sessions.
    - **Shared model:** its rollouts ended within 1 baht of each other (relative gap 3×10⁻¹⁰).
    - **Dense sticky model:** its rollouts ended about 5,000 baht apart (gap 0.65%).
    - **Speed:** training ran at the same speed as the dense head.
  - **Walk-forward (2026-11-10):** the variant `pit_plan_weekly_lstm_shared` (sticky slots), 7 folds × 3 seeds × 100k timesteps.
    - **Result:** the agent made **4.6% a year** (sticky 3.7%, first run −1.1%) and did better than the sticky agent in 5 of 7 years. It still trailed point-in-time equal weight (5.6%) and the ETF (7.1%), beating each only in 2020. Mean maximum drawdown −11.7% (equal weight −12.7%, ETF −11.2%).
    - **Significance (8 designs):** +0.08 (95% CI −0.06 to +0.23) over the sticky agent and +0.36 (+0.24 to +0.54) over the first run. Against equal weight −0.03 (−0.11 to +0.04) and against the ETF −0.15 (−0.42 to +0.08), so neither shortfall is significant. Deflated Sharpe 0.29.
    - **Slot order:** all 21 trained models gave the same rollout under both orders, to within 3×10⁻⁸. The 21 dense sticky models' annual returns moved by a median of 3.6 points (up to 24.7).
    - **Diagnostics:** turnover fell from 9.4× to 4.3× a year and the cost drag from 2.0 to 0.9 points. The portfolio is close to equal weight: 43.7 effective names out of 44.5 tradable members, a daily-return correlation of 0.995. Seed s.d. of yearly returns fell from 3.9 to 1.5 points.
    - **Cash:** 10.7% on average, but from four of the 21 models (19–79% cash each), not from market timing.
    - **Run time:** 9 h 56 min of wall time with 3 workers. Batches of three took 50 minutes to about 3 hours, slowed by battery Low Power Mode and by other heavy work on the Mac.
  - **Remaining turnover:** after the initial purchase the agent still turns over 3.4× a year (equal weight 0.9×). The head does not limit the policy's own reweighting.
- `[x]` **Seed ensemble and no-trade band (2026-11-10), evaluated on the 21 trained shared-weight models without new training.** `scripts/evaluate_pit_seed_ensemble.py` first replays every unchanged model; all matched their saved curves (gap 2×10⁻¹⁶).
  - **Designs:**
    - **Seed ensemble:** the mean of the three seeds' target weights on every decision.
    - **No-trade band:** `environment.no_trade_band: 0.005`. A holding is traded only when its target is more than 0.5 percentage points away; the width was fixed before any result. `tests/test_point_in_time_env.py` (16 tests) pass.
  - **Result:** the ensemble with the band made **5.5% a year** (equal weight 5.6%, ETF 7.1%, shared actor 4.6%). Chained, 1 baht became 1.41, as in equal weight. The band alone gave 5.3% and the ensemble alone 4.8%.
  - **Significance (13 designs):** the ensemble with the band is better than the shared actor (+0.07, 95% CI +0.03 to +0.10). Against equal weight it is +0.04 (−0.05 to +0.11) and against the ETF −0.08 (−0.36 to +0.15); neither is significant. Deflated Sharpe 0.27.
  - **Diagnostics:** after the initial purchase, turnover is 0.7× a year (equal weight 0.9×) and the cost drag 0.3 points (0.4). Average cash stays at about 10.5%, but no year depends on one seed.
  - **Caveat:** in 2020 the band added 2.7 points by leaving cash in place during the crash; outside 2020 it added 0.4 points a year, about its cost saving.
  - **Band width (sensitivity only):** 0.25, 1 and 2 points gave 5.3%, 5.8% and 9.3% a year. Outside 2020 none beats equal weight (7.0–7.7% against 8.0%). At 2 points the band is the size of a position, most stocks are never bought, and 2020's +19% came from sitting in cash until the March crash.
- `[x]` **Heuristic benchmarks (2026-11-10).** `scripts/pit_heuristic_baselines.py` adds momentum (top ten by 12-1 month return), inverse volatility (60 days) and long-only minimum variance (252 days, covariance shrunk halfway to its diagonal, 10% cap), rebalanced every 21 sessions with parameters fixed in advance. `tests/test_pit_heuristic_baselines.py` (3) pass.
  - **Result:** 5.3%, 5.0% and 4.0% a year, against 5.6% for equal weight and 7.1% for the ETF. Momentum had the deepest drawdowns (−26.5% in 2018) and 6.4× turnover a year; minimum variance lost 22.4% in 2020.
  - **Significance:** no Sharpe difference against equal weight or the ETF is significant. The DRL ensemble with the band has the highest Sharpe ratio of the active strategies (0.42 against 0.30–0.38), also not significantly.
- `[x]` **Cash capped at 20% (2026-11-19 20:05 to 2026-11-20 00:21, M5).** `PointInTimeSlotEnv` has a new `max_cash_weight` (default 1 = off): a target with more cash than the cap has its stock weights scaled up in proportion. With the cap off, nine saved models from three earlier runs replay exactly; `tests/test_point_in_time_env.py` (20 tests) pass. The variant `pit_plan_weekly_lstm_shared_cashcap` in `config/pit_walk_forward_experiment.yaml` sets the cap to 0.2, fixed before the run (Thai equity funds hold at least 80% in shares on average over the year). Same 7 folds × 3 seeds × 100k timesteps, 3 local workers on AC power, 21 of 21 tasks done (`results/pit_walk_forward_cash_cap_20261119/`). Designs 18 and 19 of the deflated Sharpe count. No HPC job.
  - **Result:** **4.4% a year**, against 4.6% without the cap. Its seed ensemble with the band made 5.0%, against 5.5% (`results/pit_cash_cap_ensemble_20261119/`; every model replayed its saved curve).
  - **Cash:** average 7.2% (10.7% without the cap), and no model above 20.2% over its year. The seed spread of annual returns fell from 1.5 to 1.0 points.
  - **The gap is 2020:** without the cap, the ensemble held 21% cash through the crash and lost 3.8%; capped, it held 9% and lost 7.9%. In the other six years the two ensembles differ by 0.02 points a year.
  - **Significance (19 designs):** capped − uncapped −0.02 (95% CI −0.09 to +0.03) for the single models and −0.05 (−0.11 to +0.02) for the ensembles; neither is significant. The capped single models trail equal weight significantly (−0.05, −0.10 to −0.02). Deflated Sharpe 0.18 for the capped ensemble; the best design (the uncapped ensemble with the band) falls to 0.22.
  - **Cap check:** `scripts/pit_cash_cap_binding.py` (`tests/test_pit_cash_cap_binding.py`, 3 tests). The policy's own cash weight exceeded 20% on 11% of the 1,023 decisions, in 4 of the 21 models; their own cash averaged 14–29% and never exceeded 38%.
  - **Attribution:** as without the cap (portfolio shift when shuffled: technical 4.1%, market 1.5%). Holding the technical inputs at their training mean, which makes the actor weight all members equally, raised the return of 17 of the 21 models, by 0.5 points a year ([report](docs/pit_walk_forward_20261107.md#follow-up-cash-capped-at-20-2026-11-19)).
- `[x]` **Macro-proxy source arm (2026-11-11).** `config/pit_walk_forward_macro.yaml`, variant `pit_plan_weekly_lstm_shared_macro`: the shared-weight agent plus the eight daily macro-proxy inputs of the five-stock ablation (USD/THB, Brent and gold 5- and 20-session returns; US 10-year yield change and 20-session return), merged by `add_macro_proxies` in `scripts/run_pit_walk_forward.py` (prices after 2022 dropped first; `tests/test_pit_macro_proxies.py`). Same 7 folds × 3 seeds × 100k timesteps, compared with the shared-weight run. It ran from 06:16 to 10:31 on 2026-11-11, with 3 local workers, after the policy-rate run finished cleanly (`results/pit_walk_forward_macro_20261111/`). No HPC job.
  - **Result:** **3.9% a year**, against 4.6% for the shared-weight run. Its seed ensemble with the band made 4.3%, against 5.5% (`results/pit_macro_ensemble_20261111/`; every model replayed its saved curve).
  - **Significance (17 designs):** ensemble with − without the macro proxies −0.08 (95% CI −0.20 to +0.06); single models −0.05 (−0.18 to +0.09); neither significant. Deflated Sharpe 0.17 for its ensemble; the best design (technical and market inputs only) falls to 0.23.
  - **Attribution:** the agent leans on the macro proxies. Shuffling them moved the portfolio by 3.8%, against 4.5% for the technical inputs and 2.1% for market context. Removing their information raised the return of 15 of 21 models, by 0.5 points a year on average. In 2017, seed 43, holding them at the training mean cut its cash from 43% to 14%.
  - **Trading:** turnover rose to 5.4× a year (4.3× without them); cost drag 1.1 points.
  - **All three input sets:** `results/pit_source_arms_combined_20261111/` compares the seed ensembles with the band: 5.5% (technical and market), 4.5% (+ policy rate) and 4.3% (+ macro proxies) ([report](docs/pit_walk_forward_20261107.md#follow-up-daily-macro-proxies-as-an-input-2026-11-11)).
- `[x]` **BOT policy-rate source arm (2026-11-11).** `config/pit_walk_forward_policy_rate.yaml`, variant `pit_plan_weekly_lstm_shared_policy`: the shared-weight agent plus five official BOT policy-rate inputs (`data.policy_rate`; each decision available from the next session; nothing after 2022). It is the same 7 folds × 3 seeds × 100k timesteps, compared with the shared-weight run. It ran from 02:38 to 06:15 on 2026-11-11, with 3 local workers, after the band run below finished cleanly (`results/pit_walk_forward_policy_20261111/`). `tests/test_pit_policy_rate.py` passes. No HPC job.
  - **Result:** **4.1% a year**, against 4.6% for the shared-weight run. Its seed ensemble with the band made 4.5%, against 5.5% (`results/pit_policy_ensemble_20261111/`; every model replayed its saved curve).
  - **Significance (15 designs):** ensemble with − without the policy rate −0.06 (95% CI −0.11 to −0.01), significant; single models −0.02 (−0.09 to +0.03). Deflated Sharpe 0.20 for its ensemble; the best design falls from 0.27 to 0.25 under the larger count.
  - **Cause:** cash that depended on the seed. Four of 21 models held more than a third in cash (one held 54% through 2017), against two without the policy rate.
  - **Attribution:** `scripts/pit_feature_group_attribution.py` (`tests/test_pit_feature_group_attribution.py`, 4 tests). Shuffling the policy-rate inputs moved the portfolio by 0.7%, against 0.9% for market context and 3.5% for the technical inputs. Holding them at their training mean changed the cash-heavy models' cash by at most 5 points.
  - **Out of range:** the policy-rate inputs left their training range in four of the seven validation years, but the attribution shows this does not explain the shortfall ([report](docs/pit_walk_forward_20261107.md#follow-up-bot-policy-rate-as-an-input-2026-11-11)).
- `[x]` **LSTM forecast benchmark on the point-in-time SET50 (2026-11-11, M6).** `scripts/pit_lstm_forecast_baseline.py` fits the five-stock study's Bi-LSTM forecaster per fold on the training years only (tradable members, every fifth session, 21-session targets that stay inside the training window) and buys the ten best positive forecasts every 21 sessions; 7 folds × 3 seeds, 3.5 minutes in all (`results/pit_lstm_forecast_20261111/`, tests in `tests/test_pit_lstm_forecast_baseline.py`).
  - **Result:** **8.1% a year**, the highest mean on the point-in-time index (ETF 7.1%, equal weight 5.6%, DRL ensemble with the band 5.5%, ridge 5.7%). Almost all of the lead came from November–December 2020 (all seeds +42–50%, equal weight +23%); without 2020 it made 7.6% against 8.0% for equal weight. Seeds disagree (2020: −14.9% to +31.2%), turnover is 15.8× a year and the cost drag 3.5 points. Mean information coefficient 0.03.
  - **Significance:** Sharpe 0.46; against equal weight +0.08 (95% CI −0.23 to +0.36), against the ETF −0.03 (−0.42 to +0.31), against the DRL ensemble with the band +0.05 (−0.25 to +0.33). None is significant ([report](docs/pit_walk_forward_20261107.md#follow-up-lstm-forecast-benchmark-2026-11-11)).
- `[x]` **Answers to RQ1–RQ6 drafted (2026-11-11, M8).** [`docs/research_question_answers_20261111.md`](docs/research_question_answers_20261111.md): each question of the implementation plan answered from today's evidence, including the negative results (no DRL design beats equal weight or the ETF; only market context helped, borderline; PPO over A2C not significant; no regime skill; BistKA reproducibility shown but efficiency at scale unmeasured).
- `[x]` **Reproducibility runbook and slim archive (2026-11-11, M8).** [`docs/reproduce_20261111.md`](docs/reproduce_20261111.md) gives one command block per stage, with package versions and input checksums; `scripts/build_slim_results_archive.py` packs code, configs, documents, receipts and run outputs without models, logs or price files, with a verified SHA-256 manifest. `scripts/build_member_price_map.py` replaces the one-off price-map step of 2026-11-07 and reproduces that map byte for byte (`--check`; `tests/test_build_member_price_map.py`, 4 tests). The archive was built after the last source arm: `results/slim_archive_20261111.tar.gz`, 28 run folders, 3,035 files, 53.8 MB, verified against its manifest, commit `d23572a`, SHA-256 `60e9687a8398…` in its receipt. Rebuilt on 2026-11-20 after the cash-capped run: `results/slim_archive_20261120.tar.gz`, 31 run folders, 3,260 files, 59.1 MB, verified, commit `9920591`, SHA-256 `5d9373933a7e…`. The first long-term-reward experiment of 2026-11-06 is left out, because two of its files exist only in iCloud and could not be read. Rebuilt on 2026-11-27 (approved in chat: "Yes, rebuild it"), after the source ablation: `results/slim_archive_20261127.tar.gz`, every run folder in the project's `results/` (73, now including the test years, the holdout, the ledger, the BistKA and five-seed runs, both ablations, the pilot's HPC smoke runs and the long-term-reward experiment, whose files can now be read) plus the source ablation's analysis logs: 74 run folders, 8,194 files, 145.4 MB (730 MB unpacked), verified twice, commit `9fb7f77`, SHA-256 `0843cbea11c7…` in its receipt. Built in the clone, since the project folder's checkout stays on `main`; the clone's two missing price receipts were copied from the project after their files' SHA-256 matched.
- `[x]` **Training with the band (2026-11-10 23:08 to 2026-11-11 02:38).** The variant `pit_plan_weekly_lstm_shared_band`, 7 folds × 3 seeds × 100k timesteps, 3 local workers, 21 of 21 tasks done (`results/pit_walk_forward_band_20261110/`). Its seed ensemble (`results/pit_band_ensemble_20261111/`) is the 13th design; every model replayed its saved curve exactly.
  - **Result:** **5.1% a year**, and 5.2% for its seed ensemble, against 4.6% without the band, 5.5% for the band added after training and 5.6% for equal weight ([report](docs/pit_walk_forward_20261107.md#follow-up-training-with-the-no-trade-band-2026-11-11)).
  - **Trading and cash:** turnover halved (2.0× a year, from 4.3×), but average cash doubled (19.2%, from 10.7%). Five of the 21 models held more than a third of the portfolio in cash over their year; one held 93% through 2018, which accounts for most of the gain.
  - **Significance (13 designs):** the ensemble against equal weight +0.01 (95% CI −0.06 to +0.12), against the shared actor +0.05 (−0.06 to +0.18), against the band at evaluation −0.02 (−0.12 to +0.12); none is significant. Deflated Sharpe 0.25.
  - **Fix in passing:** `scripts/evaluate_pit_seed_ensemble.py` refused any variant trained with a band; it now refuses only the band modes, so `--modes ensemble` evaluates such a variant in its own environment.

## Point-in-Time Universe 2012–2024 (M3) — 2026-11-07

Report: [`docs/point_in_time_universe_2012_2024_20261107.md`](docs/point_in_time_universe_2012_2024_20261107.md).

- `[x]` **Official sources.** 25 SET50/SET100 constituent files for 2012–2020 were downloaded from the SET's direct `media.set.or.th` links: 6 Excel workbooks and 19 PDFs, including 7 revisions. They are preserved in `data/external/original/set_constituent_history/` with SHA-256, size, URL and retrieval time in `data/external/set_constituent_source_manifest_2012_2020.csv`. The six 2025–2026 files are archived and hashed but **not parsed** (sealed holdout years).
- `[x]` **Importer.** `src/data/ingest_set_constituent_history_extended.py` is additive; the July importer and its 2021–2024 outputs are unchanged.
  - **PDF layouts:** it handles wrapped sector and company cells, the reserve list that restarts at rank 1, pages drawn at 4× scale, highlighted rows drawn twice, a row with no rank number, and disclaimer text overlaid on a table.
  - **Excel workbooks:** it reads the English 2012–2013 sheets and the Thai 2014 sheets. Thai sectors are mapped with the SET's own summary tables.
  - **Agreement:** on the seven 2019–2020 files the July parser can read, members, ranks and sectors agree exactly.
- `[x]` **Archive.** `data/reference/set50_set100_membership_2012_2024.csv` holds 34 lists, 3,400 rows and 227 tickers, with 50/100 members in every list and continuous intervals from 2012-01-01 to 2025-01-01.
  - **July rows:** the 2021–2024 rows are byte-identical to the July file (SHA-256 pinned), and the combined file passes the July validator.
  - **Change checks:** all 93 match. The change from each list to the next equals the source's printed Inclusion/Exclusion notes or "New Entry" marks. Revisions are checked against the list they replace, and the 2020→2021 seam against the 2021 H1 PDF.
  - **Corporate actions:** six symbol changes and the BECL/BMCL→BEM merger are recorded in `data/reference/set_symbol_changes_2012_2020.csv`.
- `[x]` 27 new tests (`tests/test_ingest_set_constituent_history_extended.py`) pass. They cover parser agreement, the layout cases above, manifest gaps and early revisions, the change checks, byte-identity of the July rows, and reproduction of the committed outputs.
  - **Neighbouring tests:** 45 of 56 constituent and V3 tests pass. The other 11 also fail on a clean checkout of the parent commit, because they need git-ignored files (`data/raw/*.csv`, `reports/…`) that the clone does not have.
- `[~]` **Survivorship gap narrowed, not closed.** Before: local Yahoo prices covered 70% of 2012–2020 SET100 member-lists. A second download on 2026-11-07 requested the 101 tickers without prices plus STECON.
  - **Result:** 58 returned data (169,342 rows, in git-ignored `data/raw/extended/set100_2012_2024_additions/` with a receipt). Their 2025–2026 rows went into the sealed holdout `data/holdout_sealed/2025_onward_set100_2012_2024_additions/`; only counts were printed.
  - **Coverage:** 2012–2020 SET100 rose from 70% to **87%** and SET50 from 78% to **86%**. 189 of 227 tickers now have prices, with renamed members mapped to their current symbol (KH→BCH, KK→KKP, BGH→BDMS, TUF→TU, MTLS→MTC, TMB→TTB).
  - **Still missing:** 38 tickers have no Yahoo prices at all (delisted or merged, for example INTUCH, DTAC, ROBINS, GLOW, ESSO, BIGC). SCB.BK only starts in 2022, as SCB X, and BANPU.BK in 2016-10. KK.BK is a different company reusing the symbol and is excluded.
  - **Map:** `member_price_map_2012_2024.csv` gives the series to use for every list and member.
  - **Done:** the session mask and the point-in-time walk-forward are in the section above.
- `[x]` `xlrd` (needed only for the 2012–2014 workbooks) is listed in `requirements-data-extensions.txt`, because `requirements.txt` belongs to the locked V2 release.

## Title-Alignment Implementation — 2026-11-06

Milestone plan: [`IMPROVEMENT_MILESTONES.md`](IMPROVEMENT_MILESTONES.md). Experiment report: [`docs/long_term_reward_experiment_20261106.md`](docs/long_term_reward_experiment_20261106.md).

- `[x]` **M1 long-term objective.** The new `src/envs/long_term_env.py` (`LongTermTradingEnv`, trained via `python -m src.train_long_term`) adds opt-in `accounting: self_financing` (security-only turnover, multiplicative costs, weight drift), `reward.type` (`simple`, `log_return`, `plan_main` with differential Sharpe, `sortino`), `drawdown_mode: increment`, `rebalance_every`, training-only random episodes, and softmax actions with a cash logit. With default options it is **bit-identical to the V2 environment**, which a randomized test checks. All new behavior lives in new modules, so **no file in the 248-file locked V2 release is changed** by this work.
- `[x]` **M2 history and holdout.** Yahoo `auto_adjust` daily history for the five starter stocks and the SET50 ETF `TDEX.BK`, 2012-01-04 → 2024-12-30, in `data/raw/extended/` with SHA-256 receipts. Yahoo returns only one row for `^SET.BK`/`^SET50.BK` as of 2026-11. A **sealed 2025-01-02 → 2026-11-05 holdout** is in `data/holdout_sealed/2025_onward/` with a manifest checksum; the script refuses to overwrite it, and nothing has been evaluated on it.
- `[x]` **M5 architecture.** `src/models/feature_extractors.py` adds `asset_lstm`, a shared per-asset LSTM over the past window plus a separate market-feature encoder, wired through `training.policy`. `training.normalize_observations` adds train-only `VecNormalize`, frozen at evaluation.
- `[x]` **M7 rigor.** `src/evaluation/benchmark_metrics.py` adds beta, alpha, tracking error, information ratio, and up/down capture. `src/evaluation/significance.py` adds stationary-bootstrap Sharpe CIs, paired Sharpe differences, and Probabilistic and Deflated Sharpe, with a CLI.
- `[~]` **M4 multi-source.** A real sentiment scorer (`src/sentiment/score_news.py`) replaces the hash: an HF sentiment classifier with label checks, or WangchanBERTa embeddings with PCA fitted on training dates only. The hash survives only as an explicit `--scorer placeholder`. A new investor-flow importer and next-session feature builder take SET trading by investor type. Fundamentals gain missing-data flags (`src/features/fundamental_flags.py`). Historical news and investor-flow files are still needed.
- `[x]` **M6 baselines.** Added the SET50 ETF buy-and-hold benchmark, monthly equal weight, a ridge 21-day forecast top-2 baseline, and an LSTM (Bi-LSTM over the past window) forecaster. Both forecasters are fitted on training dates only (`src/agents/predictive_baselines.py`, `scripts/evaluate_forecast_baselines.py`).
- `[~]` **M3 Tier B (exploratory) data.** 126/138 acquisition-union tickers, 2012–2024 (325,913 rows), are in `data/raw/extended/prices_set100_union_2012_2024.csv.gz`. A separate sealed holdout is in `data/holdout_sealed/2025_onward_set100_union/`. The 12 delisted, merged, or renamed names (BPP, BSRC, DTAC, ESSO, GULF, INTUCH, KEX, SABUY, STARK, STEC, TIDLOR, TMB) are absent from Yahoo, which measures the survivorship gap the licensed package must close. Used to train the point-in-time SET50 walk-forward (2026-11-07).
- `[x]` **First long-term experiment.** PPO × 6 designs × 3 seeds × 100k timesteps, validated on 2020–2022 under correct accounting. The V2 objective lost 48.8% through overtrading (about 75% of capital paid in costs). Log-wealth reward with weekly decisions lost 2.8%. Plan reward plus the LSTM extractor gained **+1.9% ± 1.1 (all seeds positive, lowest turnover and drawdown)**. The SET50 ETF gained +9.0%. No Sharpe ratio is statistically distinguishable from zero over this window.
- `[x]` **Seven-year walk-forward (M6/RQ5).** 7 expanding one-year folds (2016–2022) × 5 seeds × 2 DRL designs (70 models), plus ridge and LSTM forecasters and passive baselines; report in [`docs/walk_forward_reward_20261106.md`](docs/walk_forward_reward_20261106.md). The DRL LSTM agent averaged 7.6% a year against 7.1% for the SET50 ETF (beating it in 3 of 7 years), with the lowest drawdown (−11.1%). Monthly equal weight made 10.1%, and the LSTM and ridge forecasters 13.8% and 12.8%. No Sharpe difference is significant except that the MLP agent is worse than equal weight.
- `[x]` **Source ablation (M4/M6, RQ2/RQ3).** Same reward/model/seeds over the 7 walk-forward years ([`docs/source_ablation_20261106.md`](docs/source_ablation_20261106.md)): technical only 6.8% a year, + SET50 market context 8.2% (Sharpe +0.10, borderline significant), + daily macro proxies 7.1% (no gain). Fundamentals, sentiment and flow arms await data.
- `[~]` **Algorithm comparison (M6, RQ1/RQ4).** PPO vs A2C over the 7 walk-forward years ([`docs/algorithm_comparison_20261107.md`](docs/algorithm_comparison_20261107.md)): PPO 8.2% a year (4/7 years beating the ETF, −11.1% drawdown), A2C 7.3% (3/7, −13.2%), difference not significant, A2C about 4× faster. The off-policy runs were stopped locally after swapping the 8 GB Mac (about 1.9 GB of replay memory per worker); they now use memory-optimized buffers and are ready for BistKA (`slurm/walk_forward_reward_array.sbatch`).
- `[x]` **Report chapter (M8).** `docs/report_drafts/results_title_alignment_20261106.tex` is a drop-in chapter for `kvis_final_research_report.tex` (`\input` before `\chapter{DISCUSSION}`, references in `references_additions_20261106.tex`). A test build of the full report compiles cleanly (34 pages). Updated 2026-11-25 with the BistKA 300k runs: the algorithm comparison now covers all five algorithms (Table 4.4, Figure 4.3), a new section "Longer Training on the HPC Cluster" gives the 100k-against-300k results and the cluster's cost (Table 4.7, Figure 4.6), and the point-in-time tables, the interpretation and the limitations include them. The full report with the chapter compiles cleanly with XeLaTeX: 50 pages, no undefined references, no overfull boxes.
- `[x]` **Attribution (M7/RQ3).** Shuffling each data-source group on 35 models per design: the DRL LSTM agent barely reacts (weights move 5.8% technical, 2.5% market, no return effect). The MLP agent reacts strongly (27%, 19%) and loses about 2% a year when either source is destroyed.
- `[x]` **Official macro (M4).** The Bank of Thailand policy-rate decision history (207 decisions, 2000-05-23 → 2026-10-28, preserved workbook plus SHA-256 receipt) is imported fail-closed. Point-in-time features become available the session after each announcement.
- `[x]` **Thai cost model (M1).** `src/envs/thai_costs.py`: 0.157% internet commission + SET/TSD/SEC fees + 7% VAT ≈ 0.176% per side. The experiments' 0.20% per side covers it.
- `[x]` Added 52 focused tests (`tests/test_long_term_env.py`, `test_evaluation_rigor.py`, `test_feature_extractors.py`, `test_multi_source_inputs.py`, `test_predictive_baselines.py`, `test_attribution.py`, `test_bot_policy_rate.py`); all pass. They include a randomized check that `LongTermTradingEnv` with default options matches the locked V2 environment exactly. **Full existing suite (68 files, run per file): 66 pass.** The other 2 (`test_storage_safe_calibration_lineage`, `test_prepare_screening_execution_window`) fail only on drift between the working tree and the locked BistKA release that predates this work (`environment.yml`, `requirements.txt`, `src/data/source_readiness.py`, `src/envs/trading_env.py`). They are the documented September exclusions; no file in the 248-file locked release is changed by this work.
- `[!]` The disk was 96% full, so macOS kept offloading project files to iCloud, and the project `.venv/` is empty. Free space, mark the folder "Keep Downloaded", and recreate the environment before running the full suite.
- `[!]` Zero HPC jobs submitted. Canonical scientific completion is unchanged at **11/37** because this is local exploratory evidence, not a preregistered campaign stage.

## V3 Execution Readiness Completion — 2026-09-07

- `[x]` Complete the [technical readiness report](reports/v3_execution_readiness_20260907.md), six-fold workload table, validation-transition chart, and gate-first diagram. Update the README, V3 development guide, and artifact manifest.
- `[x]` Reject nonfinite values produced by preprocessing subtraction/division before output hashing. Preserve the existing regression tests; update the capsule test to the current dated receipt.
- `[x]` Pass **53 focused tests** without exclusions and **524 broader regression tests with three documented historical V2/runtime checks deselected**. Preserve exact results and exclusions in the [QA record](reports/v3_execution_readiness_20260907_qa.md).
- `[x]` Rebuild and independently verify the [7 September capsule](reports/data_quality_v3/v3_execution_capsule_readiness_20260907.json): 24 descriptors, 540 row hashes, 63 million planned timesteps, three batches, and zero authorized cells. Preserve the 4 and 6 September historical receipts.
- `[x]` Pass syntax compilation and patch-whitespace checks. All three locked V2 hashes remain unchanged; unrelated tracked diff sections match the initial snapshot.
- `[!]` Training remains blocked on the licensed package, human policy decisions, locked protocol, and reviewed V3 backend. The SETSMART packet remains unsent. **Zero HPC jobs submitted; scientific completion remains 11/37 (29.7%).**

## V3 Execution Readiness Documentation And Verification — 2026-09-06

- `[x]` Rebuild the [`540-cell plan`](reports/data_quality_v3/v3_execution_plan_20260906.csv), [`six-fold workload`](reports/data_quality_v3/v3_execution_plan_fold_workload_20260906.csv), and [`blocked capsule receipt`](reports/data_quality_v3/v3_execution_capsule_readiness_20260906.json) through the existing builder with explicit dated outputs, preserving the 4 September evidence. All sidecars are regenerated; the plan remains 30 × 6 × 3 cells, 63,000,000 planned timesteps, and three prospective batches of 180 cells.
- `[x]` Bring the README, [`V3 development guide`](docs/v3_membership_development.md), and [`artifact manifest`](docs/final_artifacts_manifest.md) into line with the six implemented contracts: deterministic plan, gate-first launcher, exact fold data, train-only preprocessing, transition-result evidence, and capsule builder. Record 719 provisional validation transitions and the distinction between context, decisions, and terminal outcomes.
- `[!]` Keep the 12-condition training denial, absent reviewed V3 runner, missing approved metric-derivation contract, and seven pending human policy decisions explicit. The licensed five-file package/calendar and untouched post-2024 holdout are still absent; the SETSMART packet remains **DRAFT — UNSENT**.
- `[x]` Submit **zero V3 HPC jobs** and leave canonical scientific completion at **11/37 = 29.7%**. This update documents and verifies structural readiness; it completes no scientific-compute stage.

## V3 Execution, Fold-Data, And Result-Evidence Update — 2026-09-04

- `[x]` Materialize an exact [`540-cell execution plan`](reports/data_quality_v3/v3_execution_plan_20260904.csv): 30 registered candidates × six chronological folds × seeds 42/43/44. Every row binds the protocol, policy, readiness receipt, candidate ledger, complete fold schedule, per-fold schedule, and its own cell identity by SHA-256.
- `[x]` Map the work deterministically into **three prospective array batches of 180 cells**—two folds per batch and no more than two future batches concurrently. Reconcile the plan to **63,000,000 timesteps** and mark all 540 cells `blocked_not_authorized`; submit **zero HPC jobs**.
- `[x]` Add a dedicated [`gate-first V3 launcher`](src/v3/trial_launcher.py). Its command surface accepts only an exact candidate ID, fold ID, seed, project root, and protocol. It invokes the locked development gate before reading execution metadata or importing a backend, rejects Boolean/unregistered seeds and any `test`/`all` or artifact override, rehashes inputs at point of use, and keeps the separate V3 runner intentionally absent.
- `[x]` Add [`fold_dataset.py`](src/v3/fold_dataset.py) to join the canonical fold schedule to exact feature and eligibility grids, materialize context + owned decisions + terminal outcomes, emit transition ledgers, and reject missing, duplicate, orphan, cross-boundary, or unauthorized rows.
- `[x]` Add [`fold_preprocessing.py`](src/v3/fold_preprocessing.py) to fit one population z-score state per fold using eligible training-decision rows only. Bind feature order, fit keys, observations, parameters, schedule, and transitions by hash; reject validation/context fitting, cross-fold state reuse, protected price/accounting scaling, and source drift.
- `[x]` Add [`result_evidence.py`](src/v3/result_evidence.py) so future candidate metrics must reconcile from every authorized validation transition. It verifies portfolio and baseline value chains, gross return minus costs/slippage, self-financing error, dates, data/preprocessor/model identities, and row hashes before aggregation.
- `[x]` Keep aggregate metric conversion blocked until the authors explicitly register the exact Sharpe, turnover, and drawdown formulas. The [`author/advisor decision packet`](docs/v3_author_decision_packet_20260904.md) consolidates all seven unresolved policy decisions and recommends precise defaults without approving them.
- `[x]` Produce the checksum-bound [`execution-capsule receipt`](reports/data_quality_v3/v3_execution_capsule_readiness_20260904.json) and [`six-fold workload table`](reports/data_quality_v3/v3_execution_plan_fold_workload_20260904.csv). The receipt records structural readiness, the live 12-condition training denial, no performance metrics, and zero HPC submissions.
- `[x]` Prepare a checksum-inventoried, **DRAFT — UNSENT** [`SETSMART request packet`](requests/setsmart_v3_20260901/README.md) containing the exact 33-field five-file schema, byte-identical 138-ticker acquisition union, license/data-protection checklist, non-data example manifest, and cover letter. Nothing was sent or uploaded.
- `[x]` Pass **50 focused adversarial tests** covering the launcher, 540-cell plan, fold slicing, train-only preprocessing, transition-result reconciliation, artifact receipt, and request packet. Preserve all three locked V2 SHA-256 baselines exactly.
- `[!]` Keep training, `test`, `all`, model ranking, and scientific-performance claims blocked. Required next inputs remain the licensed five-file market package, authoritative SET calendar, seven recorded human policy decisions, locked policies/protocol, a reviewed V3 runner, and a genuinely untouched post-2024 holdout.
- `[x]` Keep canonical whole-project completion at **11/37 = 29.7%**. This milestone closes major methodology and execution-integrity gaps but completes no scientific-compute stage.

## V3 Evaluation And Selection Readiness Update — 2026-08-20

- `[x]` Replace the absent-policy gap with a checksum-bound but deliberately unapproved [`V3 evaluation policy draft`](config/v3/evaluation_policy_draft.yaml). It defines transition ownership, context-only rows, train-only preprocessing, seed handling, the primary selection metric, deterministic tie-breakers, and a fixed candidate budget.
- `[x]` Materialize six provisional expanding half-year validation folds from 2022 H1 through 2024 H2. Validation periods do not overlap; boundary transitions are unused; and context dates may supply lagged features but cannot be scored or used to fit preprocessing or update a model.
- `[x]` Freeze **30 configurations** across five DRL algorithms, two exact hyperparameter profiles, and three training budgets, then cross them with **six folds and three seeds** for **540 planned fits and 63,000,000 planned timesteps**. This is a preregistered compute envelope, not a completed experiment.
- `[x]` Produce the deterministic [`fold schedule`](reports/data_quality_v3/v3_evaluation_fold_schedule_20260820.csv), [`candidate ledger`](reports/data_quality_v3/v3_candidate_ledger_20260820.csv), checksum-bound [`readiness receipt`](reports/data_quality_v3/v3_evaluation_policy_readiness_20260820.json), inspected [`schedule visualization`](reports/figures/v3_evaluation_fold_schedule_20260820.png), and reader-facing [`technical report`](reports/v3_evaluation_policy_readiness_20260820.md).
- `[x]` Bind the draft policy and receipt into the V3 development gate. Recompute every embedded receipt descriptor transitively, reject policy/ledger/schedule/input/implementation drift, pass structural validation, and keep every executable request closed until the full policy is locked.
- `[x]` Bound eventual HPC use to at most **three array-job submissions**, with at most **two concurrent jobs**. Submit **zero** jobs for this milestone and make no remote change.
- `[x]` Pass **77 focused V3 tests** and a **471-test broader project regression** with the same three known historical-V2 checks explicitly deselected. Preserve all three locked V2 SHA-256 baselines exactly.
- `[x]` Preserve the evidence boundary: the schedule figure shows only temporal allocation, the receipt contains no return or risk result, and no algorithm has been ranked. Canonical whole-project completion remains **11/37 = 29.7%** because no scientific-compute stage completed.
- `[!]` Keep training, `test`, and `all` blocked. The six-fold schedule is provisional until rebuilt from an authoritative licensed SET session calendar; the licensed market package, author approval of the evaluation and investability policies, a locked protocol/release, and a genuinely untouched post-2024 final holdout are still required.

## V3 Investability Lifecycle And Exit-Path Update — 2026-07-31

- `[x]` Implement [`src/v3/execution_ledger.py`](src/v3/execution_ledger.py) as a self-financing security-and-cash primitive. Measure gross security trades without double-counting cash, fund costs without borrowing, preserve frozen holdings, allow mandatory exits to override discretionary turnover caps, and carry post-return drifted weights.
- `[x]` Correct two additional V3 accounting defects: a 50% cash-to-security purchase now has 50% turnover rather than 100%, and cross-sectional returns now change the next decision's portfolio weights instead of resetting them to the previous target.
- `[x]` Add the checksum-bound but deliberately unapproved [`investability policy draft`](config/v3/investability_policy_draft.yaml), covering information timing, entry/fill behavior, suspension, halt, no-trade, membership exit, stale valuation, delisting, corporate actions, symbol continuity, and accounting.
- `[x]` Identify **62 active-to-inactive membership transitions across 54 tickers and 9 effective-session batches**. The largest observed batch contains 11 exits on 3 January 2024.
- `[x]` Extend the licensed-market gate so every exit needs continuous status until a valid liquidation bar or explicit terminal settlement. Current certified exit-path coverage is **0/62**, because the licensed status/action/symbol package is absent—not because all 62 securities were necessarily untradeable.
- `[x]` Generate the checksum-bound [`exit inventory`](reports/data_quality_v3/v3_membership_exit_path_inventory_20260731.csv), [`readiness receipt`](reports/data_quality_v3/v3_investability_policy_readiness_20260731.json), inspected [`visualization`](reports/figures/v3_membership_exit_transitions_20260731.png), and reader-facing [`technical report`](reports/v3_investability_policy_readiness_20260731.md).
- `[x]` Make the V3 evidence graph acyclic and enforce exact cross-receipt binding: the market and investability builders reject a checksummed receipt when its panel, panel sidecar, or upstream receipt descriptor belongs to a different build.
- `[x]` Map the required provider fields to official SETSMART/SET tables and prepare an advisor/institution [`academic data-support request draft`](docs/setsmart_academic_data_request_draft.md). Do not scrape public quote pages into the final training package.
- `[x]` Add a separate evaluation/selection-policy stop condition so large HPC resources cannot unlock adaptive V3 training merely by satisfying the data and investability gates.
- `[x]` Pass all **60 focused V3 tests**, deterministic evidence rebuilds, structural development-gate validation, bytecode compilation, all 14 generated-artifact checksum checks, locked-V2 hash checks, and the patch-whitespace check.
- `[x]` Pass a **454-test broader project regression** after explicitly excluding three known non-V3 checks. The unfiltered result is 454 passed and 3 failed: two correctly flag that current local dependencies/environment code no longer equal historical active-V2 release evidence, while one V2 staging subprocess lacks PyYAML in the isolated QA runtime. Do not rewrite historical V2 evidence or submit HPC work merely to silence these checks.
- `[!]` Keep the investability policy unapproved until both authors and the advisor decide maximum stale-valuation age, dividend credit timing, terminal delisting recovery, and the final closing-auction order cutoff.
- `[x]` The evaluation-policy design gap recorded on 31 July is now addressed by the 20 August checksum-bound draft and readiness evidence. Keep it unapproved and non-executable until its remaining author decisions and upstream licensed-data conditions are resolved.
- `[x]` Submit zero HPC jobs and make no remote change. Canonical whole-project completion remains **11/37 = 29.7%** because this is structural methodology work, not a completed scientific-compute stage.

## V3 Market-Package And Sector-Context Update — 2026-07-31

- `[x]` Implement a separate fail-closed V3 market-package validator in [`src/v3/market_data_readiness.py`](src/v3/market_data_readiness.py); never reuse the five-ticker private-pilot PASS receipt as broad-universe evidence.
- `[x]` Define and validate five separately bound provider components: adjusted OHLCV bars, daily trading status, authoritative SET sessions, corporate actions, and stable-instrument symbol history.
- `[x]` Add [`config/v3/market_package_manifest_template.yaml`](config/v3/market_package_manifest_template.yaml), requiring project-relative paths, SHA-256, bytes, row counts, a manifest sidecar, completeness attestations, and a license that permits research and publication of derived findings.
- `[x]` Measure the current data gap exactly: 5/138 acquisition tickers (3.62%), 4,825/96,500 point-in-time active member/session keys with bars (5.00%), 0/96,500 with explicit trading status, and 0/4,825 covered active keys with a covered same-sector peer.
- `[x]` Identify three stock-bar dates outside the provisional observed-SET membership calendar—2021-04-02, 2023-12-25, and 2024-12-25—and require an authoritative licensed session package instead of treating missing vendor index rows as exchange holidays.
- `[x]` Implement active-member-only, date-aware sector context in [`src/v3/sector_context.py`](src/v3/sector_context.py). Preserve dated `sector_as_of`, exclude inactive acquisition rows, require explicit observed-return flags, and emit contributor counts, coverage, inclusive sector returns, separately named leave-one-out peer returns, and availability evidence.
- `[x]` Correct two adversarial V3 environment defects: reindex every feature/price matrix to the fixed caller asset-slot order, and separate the mask applied to a decision from the next observation's mask in step evidence.
- `[x]` Restore a callable environment `close()` lifecycle in the minimal no-Gymnasium fallback; the focused close/determinism regression now passes without changing the locked V2 preregistration, campaign, or deployed release manifest.
- `[x]` Add future-suffix invariance coverage so perturbing or deleting later market rows cannot change eligibility through an earlier cutoff.
- `[x]` Harden the executable V3 gate so a train/validation request also requires a bound passing licensed-market receipt and a locked investability handling policy; keep `test` and `all` forbidden.
- `[x]` Generate the checksum-bound [`V3 market-package gap receipt`](reports/data_quality_v3/v3_market_package_gap_20260731.json), full checks table, coverage table, inspected chart, and reader-facing [`technical report`](reports/v3_market_package_gap_20260731.md).
- `[x]` Add the inspectable companion notebook at [`notebooks/v3_market_package_readiness.ipynb`](notebooks/v3_market_package_readiness.ipynb); validate its JSON and execute all four code cells in order against the current project data.
- `[x]` Complete 174 relevant validation checks: 39 focused V3 tests and 135 adjacent/locked-regression tests passed. Four plotting-only tests were deselected because the local QA runtime does not contain the project-declared `matplotlib` dependency.
- `[x]` Submit zero HPC jobs and make no remote change. Keep canonical whole-project completion at **11/37 = 29.7%** because this is local structural readiness work, not a completed scientific-compute stage.
- `[!]` Keep V3 model input and training blocked until the five licensed market files, authoritative calendar, license/checksum bindings, execution policy, post-2024 constituent extension, and untouched holdout pass their gates.

## V3 Point-in-Time Membership Development Update — 2026-07-31

- `[x]` Create an isolated [`src/v3/`](src/v3/) development capsule instead of changing the shared V2 environment, configurations, campaign, preregistration, or deployed release.
- `[x]` Implement a dense point-in-time membership panel with a fixed 138-slot acquisition layout, dated sector labels, exact source provenance, and a conservative next-observed-session rule for same-day revisions.
- `[x]` Materialize [`set100_membership_session_mask_2021_2024.csv.gz`](data/processed/v3_development/set100_membership_session_mask_2021_2024.csv.gz): 133,170 rows across 965 observed SET sessions, exactly 100 active SET100 members on every session, 10 source records, and zero future-record violations.
- `[x]` Delay the 11 February 2021 and 7 April 2023 revisions until the next observed sessions, 15 February 2021 and 10 April 2023, because the source PDFs provide dates but no intraday publication times.
- `[x]` Keep membership distinct from investability. Implement development eligibility as point-in-time membership AND a valid current bar AND a complete strictly prior lookback; never use next-session prices to decide today's mask.
- `[x]` Implement the isolated mask-aware environment with a fixed action dimension, a visible current mask, inactive-action zeroing, mandatory exits to cash, one-time execution costs, turnover-cap override reporting, and fail-closed current/next valuation checks.
- `[x]` Add mask-aware active equal-weight support and retain dated `MINT.BK` and `NEX.BK` sector changes.
- `[x]` Add the structurally valid but deliberately unsigned [`V3 development protocol`](config/v3/development_protocol.yaml). Its gate rejects executable training until both authors approve and lock it, and rejects `test` and `all` unconditionally in the development capsule.
- `[x]` Bind the generated panel and 10-record summary to checksum sidecars and a [`V3 readiness receipt`](reports/data_quality_v3/v3_membership_mask_readiness_20260731.json). Preserve the technical [`readiness report`](reports/v3_membership_mask_readiness_20260731.md).
- `[x]` Verify that the locked V2 preregistration, research campaign, and active storage-safe release manifest still match their recorded SHA-256 baselines.
- `[x]` Pass 22 new focused V3 membership, sector, publication-boundary, eligibility, fixed-slot, all-cash, environment, cost-accounting, valuation, deterministic-build, receipt-binding, protocol-gate, and V2-immutability tests.
- `[x]` Pass 59 checks across the final validation runs: 22 new V3 cases, 27 adjacent constituent/source/intake cases, and 10 locked-V2 preregistration/campaign/deployment cases; compilation and patch-whitespace checks also pass.
- `[x]` Submit zero HPC jobs and make zero remote changes for this milestone. Canonical whole-project campaign completion remains **11/37 = 29.7%** because no scientific-compute stage or performance result changed.
- `[!]` Keep V3 training blocked until licensed 138-ticker adjusted OHLCV, observable trading/suspension status, corporate actions, an author-approved handling policy, a locked protocol, extended post-2024 constituent history, and a genuinely untouched holdout exist.

## Main Progress Update — 2026-07-31

- `[x]` Preserve ten official SET constituent PDFs covering 2021–2024, including the published 2021 H1 and 2023 H1 revisions, under [`data/external/original/set_constituent_history/`](data/external/original/set_constituent_history/).
- `[x]` Bind every original to its SET URL, retrieval timestamp, byte count, and SHA-256 in [`data/external/set_constituent_source_manifest.csv`](data/external/set_constituent_source_manifest.csv); the preserved package contains 2,723,035 bytes.
- `[x]` Implement the fail-closed legacy/modern PDF importer in [`src/data/ingest_set_constituent_history.py`](src/data/ingest_set_constituent_history.py). It rejects raw-file drift, incomplete ranks, duplicate symbols, blank companies or sectors, malformed `.BK` mappings, count drift, sector disagreement, and SET50/SET100 subset violations.
- `[x]` Normalize ten continuous effective intervals into [`data/reference/set50_set100_membership_2021_2024.csv`](data/reference/set50_set100_membership_2021_2024.csv): 1,000 rows, exactly 50 SET50 and 100 SET100 members per interval, 138 unique tickers, and 23 canonical sectors.
- `[x]` Capture both official mid-period changes without future-membership leakage: 2021 H1 SET50 `+OR −TTW` and SET100 `+OR −TKN`; 2023 H1 SET50 `+SAWAD −DTAC` and SET100 `+SIRI +SJWD −DTAC −STARK`.
- `[x]` Implement the validated as-of resolver in [`src/data/constituent_history.py`](src/data/constituent_history.py), using half-open intervals and requiring publication before availability.
- `[x]` Generate the 138-ticker acquisition-only union at [`data/reference/set50_or_set100_universe.csv`](data/reference/set50_or_set100_universe.csv). It is explicitly not a static model universe.
- `[x]` Generate the compatibility sector map and preserve the dated classifications. Verify two genuine changes: `MINT.BK` moves from Food & Beverage to Tourism & Leisure and `NEX.BK` moves from Electronic Components to Automotive beginning with 2023 H2.
- `[x]` Write the checksum-bound source/output receipt at [`reports/data_sources/set_constituent_archive_20260731.json`](reports/data_sources/set_constituent_archive_20260731.json) and its SHA-256 sidecar. The receipt marks point-in-time membership/sector lookup eligible and model input ineligible.
- `[x]` Harden [`src/data/source_readiness.py`](src/data/source_readiness.py) so the broader-universe and sector files pass only when their receipt, sidecar, path, row count, byte count, and SHA-256 all match.
- `[x]` Advance structural external-source readiness from **1/5 to 3/5**: broader membership, dated sector history, and structurally complete revised BOT macro history are present; historical news/sentiment and licensed fundamentals remain missing.
- `[x]` Add and pass 18 focused importer, interval, boundary, no-future-leakage, deterministic-build, receipt-binding, and drift-rejection tests.
- `[x]` Produce the reader-facing [`SET constituent archive report`](reports/set_constituent_archive_readiness_20260731.md), per-interval readiness table, and inspected turnover visualization. Visually cross-check representative 2021, revised 2023, and modern 2024 source pages.
- `[x]` Preserve the scientific boundary: the locked five-ticker V2 release and preregistration are unchanged. The isolated V3 membership and development-eligibility machinery now exists, but licensed market/trading-status data and an author-approved locked V3 protocol are still required for broad-universe training.
- `[x]` Submit zero HPC jobs for this milestone. Keep canonical whole-project campaign completion unchanged at **11/37 = 29.7%** and the active graph at 9 `VERIFIED`, 1 `READY`, and 25 `PENDING`.
- `[x]` Confirm on 2026-07-31 that the VPN reaches the BistKA SSH endpoint. The key-only read-only probe was rejected because no accepted public key is configured; stop without password authentication, remote writes, or job submission pending separate explicit approval.
- `[!]` Before eventual full-screening submission, build a new manifest-locked, one-shot submission capsule that binds the authorization receipt at the final `sbatch` boundary and prevents replay. Do not modify the active 248-file release in place.

## Main Progress Update — 2026-07-26

- `[x]` Implement the standalone fail-closed full-screening execution-window gate in [`scripts/prepare_screening_execution_window.py`](scripts/prepare_screening_execution_window.py). It recomputes storage admission, verifies four live timestamps, requires empty user and account queues, checks conservative service-hour coverage, enforces at least 1 GiB of personal-group soft-quota margin, validates the fresh remote and complete local locked release, recomputes campaign state read-only, checks the exact `0-4%2` SLURM resources, and never calls `sbatch`.
- `[x]` Add 51 focused execution-window test cases covering exact success, stale quota/write/preflight evidence, canonical smoke binding, scheduler checksum and semantic failures, frozen integer-only safety-policy floors (including NaN and Boolean rejection), same-stamp operational evidence and receipt paths, conservative credit, low margin, user- and account-level queue state, local and live release drift, full local/remote inventory, wrong array/resources, QOS flags/duplicate resources, partition state/time, optional module-list failures, gate-issued sealed receipt creation, fabricated dictionary/direct-constructor rejection, intermediate-symlink rejection, exclusive-write enforcement, expired-write rejection, and byte-for-byte no-mutation holds.
- `[x]` Implement [`scripts/render_authorized_screening.py`](scripts/render_authorized_screening.py), the supported render-only consumer. It verifies the receipt/sidecar and invariants, reruns the entire live gate at wall time, requires exact evidence identity, claims the receipt exactly once, binds the rendered attempt in a consumption record, and never executes the rendered SLURM command.
- `[x]` Add 23 focused consumer cases for revalidation, receipt/evidence stamp binding, strict and advancing TTL, live hold, Boolean-policy rejection, evidence drift, copied/distinct and concurrent receipt replay, stage-wide locking, preexisting-attempt rejection, symlinked output-directory/leaf rejection across the command, attempt, status-report, and event-log paths, immutable-attempt/command-export linkage, failure recording, and removal of public clock/provider overrides. Pass **74 authorization/render-focused cases and 124 authorization/quota/storage cases together**.
- `[x]` Reconnect to BistKA through the VPN and capture authoritative checksum-bound scheduler/release, quota/write-probe, and 248-file live-preflight evidence at 14:37 UTC without submitting a job.
- `[x]` Verify empty `s00658` and whole-account `25sfcs03` queues, `compute-long` up with a four-day limit, 9,978.72 project service hours, exact QOS limits, exact deployed bundle/manifest hashes, and a fresh 248/248-file remote preflight.
- `[x]` Preserve the fresh evidence under [`campaigns/large_scale_thai_drl_v2/operational/screening_capacity/`](campaigns/large_scale_thai_drl_v2/operational/screening_capacity/) so it does not alter the broad historical capacity-stage glob.
- `[!]` Hold the full screening: the final 6,806,358,016-byte group soft headroom exceeds the recomputed 6,475,756,231-byte requirement by only 330,601,785 bytes (0.308 GiB), below the new 1 GiB authorization minimum. At least 743,140,039 additional bytes (0.692 GiB) of safe headroom are needed.
- `[x]` Confirm the hold returned exit code `2`, created no authorization receipt, rendered no attempt, submitted zero jobs, and left the active graph at 9 `VERIFIED`, 1 `READY`, and 25 `PENDING`.
- `[x]` Re-run the hardened CLI near evidence expiry and confirm it independently added `execution_window_ttl_below_minimum` when only 70 seconds remained, still wrote no receipt, and remained fail-closed.
- `[x]` Close the final review bypasses: production cannot raise the 15-minute age/skew limits or lower the 120-second TTL/1 GiB margin/reserve floors, including through non-integer/NaN values; the CLI accepts only a same-stamp evidence triplet in the operational directory; only an unmodified gate-issued in-process capability can be written; output path components cannot be symlinks; and exclusive creation prevents receipt overwrite races.
- `[!]` Carry same-user time-of-check/time-of-use hardening into the next manifest-locked controller release: replace the controller's status, event-log, and command writers with no-follow, directory-bound publication before permitting eventual script execution. Static/pre-existing symlinks are already rejected by the supported consumer; do not drift the deployed release in place.
- `[!]` Keep direct use of `src.campaigns.control commands --stage screening` and direct execution of the generated `screening.sh` outside the supported workflow. The consumer now serializes rendering with an evidence-identity ledger and permanent stage lock, but mandatory TTL/receipt enforcement at the eventual `sbatch` boundary requires a new release, deployment, and remote preflight before it can replace the active 248-file release.
- `[x]` Record the exact evidence and decision in [`reports/screening_execution_window_hold_20260726.md`](reports/screening_execution_window_hold_20260726.md).
- `[x]` Keep canonical whole-project progress unchanged at **11/37 = 29.7%** because no scientific compute stage completed.

## Main Progress Update — 2026-07-25

- `[x]` Re-audit the active V2 campaign: the full validation screening remains the only `READY` scientific stage, with 150/150 trials still unsubmitted and no new HPC jobs submitted in this work session.
- `[!]` Confirm that `10.205.100.101` currently routes through the home interface instead of a VPN interface. Live BistKA queue, credit, quota, write-probe, and submission actions therefore remain unavailable until the VPN route is restored.
- `[x]` Implement an atomic full-screening fetch/import gate in [`scripts/fetch_bistka_screening_storage_safe_results.sh`](scripts/fetch_bistka_screening_storage_safe_results.sh).
- `[x]` Implement strict 150-trial validation in [`scripts/validate_screening_storage_safe_results.py`](scripts/validate_screening_storage_safe_results.py): five completed SLURM array elements, exact immutable attempt/release/preflight/config/data lineage, complete task summaries, all trial identities, finite validation objectives, 150 retention receipts, zero checkpoint paths, content fingerprinting, and an isolated aggregation dry run.
- `[x]` Add eight focused tests for the full-screening import path; all eight pass.
- `[x]` Locate and retrieve the official no-key Bank of Thailand `EC_EI_002_S2` full-history CSV. Preserve the 24,755-byte source vintage at [`data/external/original/EC_EI_002_S2_ENG_ALL_20260725.CSV`](data/external/original/EC_EI_002_S2_ENG_ALL_20260725.CSV), SHA-256 `03851a69b651320d45230df97a3eedf3d3eea04ba2b94384445c3a2a3cd79636`.
- `[x]` Implement a fail-closed transposed-export normalizer in [`src/data/ingest_bot_historical_export.py`](src/data/ingest_bot_historical_export.py), including source preservation, exact metric/month completeness checks, revision flags, source URLs, retrieval timestamp, checksums, and a scientific-eligibility receipt.
- `[x]` Normalize October 2020–December 2024 to [`data/external/bot_historical_macro.csv`](data/external/bot_historical_macro.csv): 459 rows, 51 monthly periods, nine indicators, zero missing numeric observations.
- `[x]` Advance structural external-source readiness from 0/5 to 1/5: official macro history is present; broader universe, full sector mapping, historical news, and licensed fundamentals remain absent.
- `[x]` Build [`data/processed/features_real_ohlcv_official_macro_revised_exploratory.csv`](data/processed/features_real_ohlcv_official_macro_revised_exploratory.csv): 4,840 rows, 968 dates, five tickers, five populated BOT feature columns, 48 joined release dates, and zero joins to a future scheduled release date.
- `[!]` Keep the BOT table outside causal or publication-grade backtesting. All 459 retained observations are marked revised, so the current full-history download is not a point-in-time vintage. Vintage snapshots or another point-in-time source are still required before official-macro performance claims or the preregistered protocol gate can pass.
- `[x]` Add a standalone fail-closed revised-history builder and validator. The builder requires the visibly named `--acknowledge-revised-history` flag, binds the source receipt, writes only explicitly exploratory outputs, and leaves the legacy `data/raw/bot_official_macro.csv` model-input path untouched.
- `[x]` Validate the exploratory merge with a checksum-bound receipt at [`reports/data_sources/bot_macro_exploratory_feature_validation_20260725.json`](reports/data_sources/bot_macro_exploratory_feature_validation_20260725.json).
- `[x]` Pass 24 focused screening/data tests together: eight screening-gate tests, seven new BOT normalizer/builder/integration tests, and nine existing intake/source-readiness regression tests.
- `[x]` Reconcile the active release after detecting plotting-script drift: preserve the dynamic job-label implementation as [`scripts/plot_vector_calibration_dynamic_job.py`](scripts/plot_vector_calibration_dynamic_job.py), restore the manifest-locked path exactly, and reverify the active graph at 9 `VERIFIED`, 1 `READY`, and 25 `PENDING`.
- `[x]` Record this work and its evidence boundary in [`reports/main_progress_update_20260725.md`](reports/main_progress_update_20260725.md).

## Large-Scale Campaign Status — 2026-07-17

- **Whole-project campaign completion:** **29.7%** by the canonical verified-stage denominator (`11/37`); one additional stage is technically ready and 25 are pending. The active consolidated graph is **9 VERIFIED, 1 READY, 25 PENDING** across 35 stages. Its 9/35 native fraction is structural—not a loss of progress—because `calibration_lineage` consolidates three former gates into one.
- `[x]` Resolve the observed-data campaign to 28 dependency-gated stages, 498 planned model runs, and 29.44 million requested timesteps.
- `[x]` Apply and verify corrected exact-release deployment `6d66448341c780c5b90a2d2d54cf2b4d4bebd972a18885aad727a05ff8236aaa` on BistKA.
- `[x]` Bind calibration and screening to the exact corrected `data/processed/features_real_ohlcv_market.csv` (2,183,530 bytes; SHA-256 `b877b08ed7a022db47739423291df0232ce377869cb7e0de6162ab82291ac6cc`).
- `[x]` Submit exactly five calibration-related jobs in the historical V1 pass: `3525`, `3526`, `3528`, `3529`, and `3530`; stop all further V1 submissions after reaching that pass's five-job ceiling.
- `[x]` Quarantine rejected result artifacts from diagnostic job `3528` and stale-data job `3529` under [`reports/rejected_calibration/20260715_quota_and_data_shadow/`](reports/rejected_calibration/20260715_quota_and_data_shadow/); retain scheduler logs for all five jobs under [`logs/`](logs/) and exclude every rejected artifact from accepted evidence.
- `[x]` Accept combined recovery job `3530` only after its attempt-, release-, preflight-, data-, and output-bound receipts passed locally.
- `[x]` Verify the vector benchmark and select `num_envs: 1`; median throughput for 1/2/4/8/16 environments is 347.9200/265.9007/217.0773/143.4171/83.6104 samples/second.
- `[x]` Record maximum process-tree RSS for 1/2/4/8/16 environments as 602.484/1,641.066/2,661.281/4,690.129/8,768.617 MiB.
- `[x]` Verify fixed-seed determinism across two independent processes for 549 steps.
- `[x]` Materialize `num_envs: 1`, deploy the calibrated screening overlay, and verify its exact-release BistKA preflight.
- `[x]` Preserve the accepted V1 campaign boundary at 10 `VERIFIED`, 1 `READY` (`screening`), and 17 `PENDING`; V1 screening remained unsubmitted after the historical five-job ceiling was reached.
- `[x]` Freeze the accepted V1 state as a 20-artifact historical snapshot with SHA-256 `883bebea341c9173acb60a52e19d9a88fb68ca842124be2c4e67190e02cf1c7d`.
- `[x]` Implement the strict V2 campaign as 37 dependency-gated stages with six concrete deployment/preflight pairs, 503 planned runs, 29,450,240 requested timesteps, and 23 bounded SLURM array elements.
- `[x]` Implement five cumulative profiles—screening, budget, nested, protocol, and stress—that inherit the prior exact manifest and add newly locked evidence.
- `[x]` Require every aggregate stage to inherit its `run_source` release, preflight, and effective runtime configurations and fail closed on a missing or mismatched binding.
- `[x]` Bind validation decisions and protocol-lock selection inputs to exact evidence from currently `VERIFIED` aggregate gates; reject newer unverified glob matches.
- `[x]` Build, deploy, and verify the current V2 base release `4b7d1d4b887bf08675bc664683b06f0fb103369016f7233e6caeb594e41ee382`.
- `[x]` Capture live BistKA V2 deployment capacity in [`reports/bistka_capacity_v2_20260716.txt`](reports/bistka_capacity_v2_20260716.txt): project storage 36.31 GiB/300 GiB, project credit 9,984.12 SHr remaining, user credit 496.25 SHr remaining, and an empty queue.
- `[x]` Atomically apply V2 base release `4b7d1d4b887bf08675bc664683b06f0fb103369016f7233e6caeb594e41ee382` to BistKA.
- `[x]` Verify the returned [`reports/bistka_calibration_v2_preflight.json`](reports/bistka_calibration_v2_preflight.json): `bistka-master`, exact release and observed-market binding, execution eligible, and no validation issues.
- `[x]` Verify the deployed bundle marker, both remote manifest hashes, receipt hash, cleanup of release temporary/backup files, and an empty post-apply queue.
- `[x]` Preserve the checksum-bound [`V1-to-V2 calibration migration receipt`](campaigns/large_scale_thai_drl_v2/imports/archive/v1_calibration_evidence_before_dependency_lock_20260716.json), SHA-256 `405ce3758b763fd94e82ac3a45f6d20d3fac803ce16d786c370b4b3a364a299c`, as archived historical compatibility evidence for accepted source job `3530`.
- `[x]` Run fresh release-native V2 vector calibration in job `3540`; verify its attempt-, release-, preflight-, data-, runtime-, and output-bound receipts and retain measured `num_envs: 1`.
- `[x]` Run fresh release-native V2 independent-process determinism in job `3541`; verify deterministic reproduction and exact provenance.
- `[x]` Restrict calibration compatibility normalization to the non-computational `project.name` field; verify both configurations normalize to SHA-256 `7a413f1f023b8ca942092f516bbc6e2463336b02cc39b89c55e67708bfba92e7`.
- `[x]` Materialize the V2 locked screening configuration with SHA-256 `d7b6ab71ede33ae4c4106fded3078b9a4eb3c56af345e67960061feea1897c1e`.
- `[x]` Build and apply the current cumulative V2 screening release `ef89ff5a738c5b25460ae40ad7789239134d761ce511a36665f857e01e3d74b4`, manifest SHA-256 `d9a1fd96af46cfe022d12b38d2de97642296a4a1f66928bbbbf3669af4dcfd86`.
- `[x]` Verify [`reports/bistka_screening_v2_preflight.json`](reports/bistka_screening_v2_preflight.json), SHA-256 `99ff875694ff47b6a02541718b6af93699de1f789ef35effaefe24d2e9655951`, against that exact cumulative release.
- `[x]` Preserve failed screening-smoke job `3542` under [`campaigns/large_scale_thai_drl_v2/incidents/screening_smoke_3542/`](campaigns/large_scale_thai_drl_v2/incidents/screening_smoke_3542/); its exact failure was a checkpoint write rejected after the personal Unix group `s00658` exceeded its soft quota and grace period.
- `[x]` Recover without deleting research evidence: clean the reproducible package cache, relocate all historical `final_archive/*.tar.gz` files to project-owned storage with SHA-256 verification, and retain their documented paths as verified symlinks.
- `[x]` Complete and strictly verify the five-algorithm screening smoke in retry job `3543`; all five manifests are complete and bound to the exact attempt, release, preflight, configuration, and observed feature data.
- `[x]` Verify smoke-based full-screening runtime projections for PPO, A2C, DDPG, TD3, and SAC are all below the 72-hour limit.
- `[!]` Do not submit the original full-screening path: the measured 6.45 GiB personal-group soft-quota headroom is below its approximately 7.69 GiB projected output before logs and metadata.
- `[x]` Record the fresh read-only quota evidence in [`reports/screening_capacity_post_smoke_20260717.txt`](reports/screening_capacity_post_smoke_20260717.txt) and the checksum-backed operational hold in [`reports/screening_capacity_decision_20260717.json`](reports/screening_capacity_decision_20260717.json).
- `[x]` Implement a storage-safe screening runner that suppresses redundant checkpoint writes before the job `3542` failure point, retains final models and scientific evidence, emits checksum-bound per-trial retention receipts, and rejects unsafe reuse.
- `[x]` Implement a fail-closed capacity gate with strict group/project quota parsing, exact sidecars, a direct-child 1 MiB `fsync` write probe, byte/inode checks, and a 15-minute evidence-freshness limit.
- `[x]` Capture checksum-bound BistKA quota/write evidence and compute a conservative point-in-time candidate pass: 3.854 GiB retained including receipt/task-summary budgets, 3.840 GiB of checkpoint writes avoided, 49.88% net reduction, 6.031 GiB safety-adjusted requirement, and 0.420 GiB margin beneath measured group soft headroom.
- `[x]` Implement a dedicated five-algorithm storage-safe smoke adapter and SLURM entrypoint that require valid retention receipts, reject checkpoint inventory paths, emit a separate checksum-bound gate receipt, and restore all temporary hooks on failure.
- `[x]` Build the deterministic 218-file storage-safe candidate release `16ca55f9264a54e3bc86ecf51d2e4b3ab0c4e85ddb80f22e7dd8585a466a3dc2`; validate its manifest and bundle twice with identical identities and perform a local dry run.
- `[x]` Preserve the prior control plane and active release in a rollback archive with SHA-256 `5dd485c41ee5e287c893081f760f1f496fb458e1e1097e691fb64e254e822aee`; accept pre-cutover calibration without recomputation through lineage receipt SHA-256 `25cda3f51aeb200353064e495fd58484ade711f36ca575c9633ae231e069c807`.
- `[x]` Build the deterministic 248-file final cutover release `56358f2a4996f654426814d88e622b7f217ac89bfc02f8bbdacc27e66873b55e`, manifest SHA-256 `439b590bc4a85f03a6d98723ee3d28e40acdc00d95bdfbf48d310f07d867e25c`, and bundle SHA-256 `a5135665dd14fdfcd0a5dcdbfab70a7e6f88fd78fc75ff946df9851c01a4072e`.
- `[x]` Apply the final release atomically with rollback available and verify [`reports/bistka_screening_storage_safe_cutover_v2_preflight.json`](reports/bistka_screening_storage_safe_cutover_v2_preflight.json), SHA-256 `1ccac9827e2f018927d711c0fb0918119c79f8721bd6d82d3d08ed026ab59f0c`: exact release, 248/248 files, observed data, runtime packages, and no issues.
- `[x]` Capture a fresh pre-smoke capacity pass with 448,098,472 bytes (0.417 GiB) modeled margin and submit exactly one new cutover-window job, storage-safe smoke `3550`.
- `[x]` Verify job `3550` as `COMPLETED` with five complete manifests, five checksum-bound retention receipts, zero checkpoint paths, and a passing dedicated storage-safe gate.
- `[x]` Confirm the replacement smoke used 137,777,145 bytes versus 275,209,516 bytes for job `3543`, an observed reduction of approximately 49.94% despite seven additional evidence files.
- `[x]` Confirm all job-`3550` full-task projections remain below 72 hours: PPO 3.7285 h, A2C 0.2556 h, DDPG 20.4114 h, TD3 21.1114 h, and SAC 21.5986 h.
- `[x]` Recapture post-smoke capacity: all eight quota checks and the write probe passed, but modeled margin narrowed to 331,455,656 bytes (0.309 GiB) and the 15-minute receipt is now historical.
- `[x]` Reach the active consolidated V2 state of 9 `VERIFIED`, 1 `READY` (`screening`), and 25 `PENDING` across 35 stages while retaining **11/37 (29.7%)** as the canonical whole-project progress denominator.
- `[x]` Record five V2 submissions to date—`3540`, `3541`, `3542`, `3543`, and `3550`—with only job `3550` submitted in the final cutover window. The full-screening array remains unsubmitted.
- `[x]` Pass the expanded local regression suite with 293 tests on 2026-07-17; compilation, shell syntax, active/candidate/final manifest and bundle validation, lineage, rollback, import, checksum, and whitespace checks also pass.
- `[!]` Keep feature ablation blocked until observed macro and fundamental tables pass readiness, or formally amend the preregistered feature scope before test access.
- `[x]` Record the accepted/rejected execution history and evidence links in [`reports/bistka_calibration_execution_20260715.md`](reports/bistka_calibration_execution_20260715.md).
- `[x]` Record the V2 implementation, evidence, limitations, and bounded submission plan in [`reports/v2_control_plane_implementation_20260715.md`](reports/v2_control_plane_implementation_20260715.md).
- `[x]` Record the checksum-bound compatibility proof, migrated evidence, exact releases, limitations, and zero-job outcome in [`reports/v1_to_v2_calibration_migration_20260716.md`](reports/v1_to_v2_calibration_migration_20260716.md).
- `[x]` Record the screening-smoke execution, quota incident, lossless recovery, observed runtime projections, storage projection, and submission decision in [`reports/screening_smoke_execution_20260716.md`](reports/screening_smoke_execution_20260716.md).
- `[x]` Record the storage-safe implementation, measured capacity, deterministic candidate release, limitations, and controlled cutover in [`reports/screening_storage_safe_release_candidate_20260717.md`](reports/screening_storage_safe_release_candidate_20260717.md).
- `[x]` Record the applied cutover, exact preflight, job `3550`, post-smoke capacity, progress accounting, limitations, and next execution window in [`reports/screening_storage_safe_cutover_execution_20260717.md`](reports/screening_storage_safe_cutover_execution_20260717.md).

## Communication And Process Reporting — 2026-07-20

- `[x]` Produce a seven-slide, self-guided English HPC Showcase presentation explaining the project and the significance of HPC for a general audience, with no speaker required.
- `[x]` Produce a matching Thai-English presentation and visually verify that Thai typography renders correctly in both the editable PPTX and display PDF.
- `[x]` Preserve editable slide copy in [`reports/hpc_showcase_hpc_presentation_draft_20260720.md`](reports/hpc_showcase_hpc_presentation_draft_20260720.md).
- `[x]` Produce five focused, four-page PDF reports covering the research gap, storage-safe cutover, HPC job/capacity audit, reproducibility/provenance, and next-phase execution plan.
- `[x]` Render and visually inspect all 14 PPTX slides, 14 presentation-PDF pages, and 20 technical-report pages; verify presentation overflow and technical-report text/page bounds.
- `[x]` Keep public and technical reporting aligned with the accepted evidence boundary: 11/37 canonical completion (29.7%), job `3550` completed, 49.94% observed smoke-output reduction, and full screening unsubmitted.
- `[x]` Rebuild the HPC Showcase communication as one-page English and Thai-English posters using page 2 of the supplied 1:2 school poster template; preserve its project-summary, HPC/software, four evidence windows, central team-photo, and two team-perspective regions.
- `[x]` Export both template-based posters as editable PPTX files and visually faithful 1134 x 2268 pt PDFs; render both at 3024 x 6048 pixels and confirm zero slide overflow.
- `[~]` Public-poster content is ready, but the central team photo and the two drafted member-perspective paragraphs still require member-provided/approved inputs before final printing.

## Current Snapshot

- `[x]` Local project scaffold exists.
- `[x]` BistKA HPC project directory created: `/lustrefs/project/25sfcs03/drl_thai_stock`.
- `[x]` BistKA conda environment created: `/lustrefs/project/25sfcs03/envs/drl_env`.
- `[x]` Synthetic pilot pipeline runs end-to-end.
- `[x]` Trading environment, baselines, PPO training, metrics, action logging, and comparison summaries are implemented.
- `[x]` Latest verified HPC PPO technical run: `results/run_2850`.
- `[x]` Latest verified HPC tests: `53 passed` on 2026-05-31 after adding ticker-universe CSV support.
- `[x]` Buy-and-hold and moving-average crossover baselines are implemented and verified on HPC.
- `[x]` Mean-variance baseline is implemented and verified on HPC.
- `[x]` Result plotting utility for equity curves, drawdowns, turnover, and action weights is implemented and verified on HPC.
- `[x]` Latest local syntax check: `python3 -m compileall -q src tests` passed on 2026-05-30.
- `[x]` Latest local syntax check after Optuna trial-runner edits: `python3 -m compileall -q src tests` passed on 2026-05-30.
- `[x]` Latest local syntax check after walk-forward/report edits: `python3 -m compileall -q src tests` passed on 2026-05-30.
- `[x]` Latest local syntax check after file-separation helper script: `python3 -m compileall -q src tests scripts` passed on 2026-05-30.
- `[x]` Latest local syntax check after walk-forward runner edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-30.
- `[x]` Latest local syntax check after walk-forward aggregation edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-30.
- `[x]` Latest local syntax check after ablation tooling edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-30.
- `[x]` Latest local syntax check after regime-test edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-31.
- `[x]` Latest local syntax check after SET index feature edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-31.
- `[x]` Latest local syntax check after market-context config activation: `python3 -m compileall -q src tests scripts` passed on 2026-05-31.
- `[x]` Latest local syntax check after sentiment ingestion/merge edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-31.
- `[x]` Latest local syntax check after official macro ingestion/merge edits: `python3 -m compileall -q src tests scripts` passed on 2026-05-31.
- `[x]` Latest local syntax/notebook validation after data-quality notebook addition: `python3 -m compileall -q src tests scripts` and `python3 -m json.tool notebooks/data_quality_overview.ipynb` passed on 2026-05-31.
- `[x]` Latest local syntax check after historical sentiment CSV importer addition: `python3 -m compileall -q src tests scripts` passed on 2026-05-31.
- `[x]` Latest HPC validation after sector-index probe addition: `python -m compileall -q src tests scripts` and full `python -m pytest -q` passed with 43 tests on 2026-05-31.
- `[x]` Latest HPC validation after official macro CSV importer addition: `python -m compileall -q src tests scripts` and full `python -m pytest -q` passed with 46 tests on 2026-05-31.
- `[x]` Latest HPC validation after historical sentiment CSV importer addition: focused importer tests passed with 3 tests, CLI smoke test passed, and full `python -m pytest -q` passed with 49 tests on 2026-05-31.
- `[x]` Latest HPC validation after ticker-universe CSV support: focused ticker-universe tests passed with 4 tests, config resolver smoke test passed, and full `python -m pytest -q` passed with 53 tests on 2026-05-31.
- `[x]` Latest local full test validation: `.venv/bin/python -m pytest -q` passed with 53 tests on 2026-06-09 after creating a Python 3.11 local environment.
- `[x]` SET market-index ingestion and market-context feature merge implemented and verified on HPC.
- `[x]` SET index raw data collected on HPC: `data/raw/prices_market_indices.csv`.
- `[x]` Real OHLCV + SET market-context feature table built on HPC: `data/processed/features_real_ohlcv_market.parquet`.
- `[x]` Latest SET market-context pilot completed on HPC: `results/real_ohlcv_market_pilot_20260531`.
- `[x]` Pilot sector mapping added for the five starter tickers: `data/reference/sector_mapping_thai_pilot.csv`.
- `[~]` SET sector-index Yahoo candidate probe added and run on HPC: `data/raw/sector_index_yahoo_probe.csv`; only banking symbol `^BANK` was usable.
- `[x]` Real OHLCV + SET + sector-context feature table built on HPC: `data/processed/features_real_ohlcv_sector.parquet`.
- `[x]` Latest sector-context pilot completed on HPC: `results/real_ohlcv_sector_pilot_20260531`.
- `[x]` Yahoo Finance macro proxy ingestion added and verified on HPC: `data/raw/prices_macro_yahoo.csv`.
- `[x]` Real OHLCV + SET + sector + macro-proxy feature table built on HPC: `data/processed/features_real_ohlcv_macro.parquet`.
- `[x]` Latest macro-proxy pilot completed on HPC: `results/real_ohlcv_macro_pilot_20260531`.
- `[x]` Yahoo Finance annual and quarterly fundamentals ingestion added and verified on HPC: `data/raw/fundamentals_yahoo_quarterly.csv`.
- `[x]` Real OHLCV + SET + sector + macro-proxy + fundamentals feature table built on HPC: `data/processed/features_real_ohlcv_fundamentals.parquet`.
- `[x]` Latest fundamentals pilot completed on HPC: `results/real_ohlcv_fundamentals_pilot_20260531`.
- `[x]` Yahoo Finance latest-news probe added and run on HPC: `data/raw/news_yahoo_latest.csv`.
- `[x]` Daily sentiment extraction and no-lookahead sentiment merge scaffold implemented and verified on HPC.
- `[x]` Historical sentiment/news CSV importer added and verified on HPC: `src/data/ingest_sentiment_csv.py`.
- `[x]` Real OHLCV + SET + sector + macro-proxy + fundamentals + sentiment scaffold feature table built on HPC: `data/processed/features_real_ohlcv_sentiment.parquet`.
- `[!]` Yahoo latest-news probe returned only 11 rows dated 2025-06-24 to 2026-03-31, so it does not overlap the 2021-2024 modeling window and cannot support a valid historical sentiment pilot. A historical CSV import path is now implemented and verified on HPC.
- `[x]` Bank of Thailand official macro source probe and release-date merge scaffold implemented and verified on HPC.
- `[x]` BOT Leading Economic Indicator latest-table probe collected historically on HPC at `data/raw/bot_official_macro.csv`; it is not the current local exploratory input.
- `[x]` Real OHLCV + SET + sector + macro-proxy + fundamentals + official macro scaffold feature table built on HPC: `data/processed/features_real_ohlcv_official_macro.parquet`.
- `[x]` Record that the original 54-row web-table probe dated 2025-11-01 to 2026-04-01 did not overlap the modeling window. The later official full-history export closes structural coverage only; its revised values still do not satisfy point-in-time eligibility.
- `[x]` Official macro historical CSV importer added and verified on HPC: `src/data/ingest_official_macro_csv.py`.
- `[x]` Regime/stress-test config and runner implemented and verified on HPC.
- `[x]` Latest regime/stress test completed on HPC: `results/regime_tests_real_ohlcv_20260531`.
- `[x]` Real-OHLCV ablation configs, SLURM array script, and aggregation utility implemented and verified on HPC.
- `[x]` Latest ablation pilot completed on HPC: `results/ablation_pilot_2871`.
- `[x]` Latest algorithm comparison job completed on HPC: `results/algo_compare_2853`.
- `[x]` Train/validation/test split wiring added for training and baseline evaluation, verified on HPC.
- `[x]` Latest split-aware PPO/A2C validation comparison completed on HPC: `results/algo_compare_2853`.
- `[x]` Leakage check utilities added for date/ticker duplicates, split boundaries, and future release dates; verified on HPC.
- `[x]` Real Thai OHLCV starter ingestion added via Yahoo Finance/yfinance schema and verified on HPC.
- `[x]` Ticker-universe CSV resolver added and verified on HPC for real OHLCV, fundamentals, and latest-news ingestion: `src/data/ticker_universe.py`.
- `[x]` Starter ticker-universe CSV and example config added and verified on HPC: `data/reference/thai_starter_universe.csv`, `config/real_ohlcv_universe_csv.yaml`.
- `[x]` External-data handoff templates added for broad ticker universe, sector mapping, official macro, historical sentiment/news, and fundamentals: `data/reference/*_template.csv`.
- `[x]` External-source readiness checker added: `python -m src.data.source_readiness --output reports/source_readiness.csv`.
- `[x]` External-data handoff guide added: `docs/external_data_handoff.md`.
- `[x]` Real OHLCV feature table built on HPC: `data/processed/features_real_ohlcv.parquet`.
- `[x]` Real OHLCV feature table passed leakage and split-boundary checks on HPC.
- `[x]` Synthetic-regeneration guard added and verified so non-synthetic configs cannot overwrite real feature tables.
- `[x]` Latest real-OHLCV PPO/A2C validation comparison completed on HPC: `results/real_ohlcv_compare_2855`.
- `[x]` Real-data Optuna trial runner implemented, uploaded, and verified through SLURM sanity job `2856`.
- `[x]` Optuna trial aggregation utility implemented and verified on HPC.
- `[x]` Latest real-OHLCV Optuna search completed on HPC: `results/optuna_search_fixed_2863`.
- `[x]` Best Optuna PPO config prepared and run on HPC: `config/best_ppo_real_ohlcv.yaml`, job `2868`.
- `[x]` Final methodology/results writeup drafted and uploaded: `docs/final_methodology_results.md`.
- `[x]` Real OHLCV data-quality report generated on HPC: `reports/data_quality/real_ohlcv_data_quality.md`.
- `[x]` Walk-forward window config and summary writer implemented and verified on HPC: `results/walk_forward_summary_check/walk_forward_summary.csv`.
- `[x]` Walk-forward per-window training runner and SLURM array script implemented and verified on HPC.
- `[x]` Walk-forward aggregation utility implemented and verified on HPC.
- `[x]` Latest walk-forward pilot completed on HPC: `results/walk_forward_pilot_2869`.
- `[x]` File-separation snapshot helper added: `scripts/file_separation_snapshot.py`.
- `[x]` Final artifact manifest uploaded: `docs/final_artifacts_manifest.md`.
- `[x]` Final methodology/results report converted to LaTeX locally: `final_methodology_results.tex`.
- `[x]` Comprehensive introduction and literature review written in LaTeX and compiled locally: `comprehensive_introduction_literature_review.pdf` has 11 pages.
- `[x]` Latest local documentation/source-readiness artifacts synced to BistKA on 2026-06-09 by pulling the pushed GitHub `main` archive into `/lustrefs/project/25sfcs03/drl_thai_stock`.
- `[x]` HPC source-readiness check ran on 2026-06-09 and wrote `reports/source_readiness.csv`; it correctly reports the five expected missing external source files.
- `[x]` BistKA sync status and verified GitHub-archive refresh method documented: `hpc/hpc_sync_status.md`.
- `[x]` Full external-data config and rebuild-order guide added: `config/real_ohlcv_full_external.yaml`, `docs/full_external_rebuild.md`.
- `[x]` Full external-data config and rebuild guide synced to BistKA on 2026-06-09; HPC source-readiness still correctly reports the five missing provider files.
- `[x]` External data provider request packet and email template added: `docs/external_data_provider_request.md`.
- `[x]` External data provider request packet synced to BistKA on 2026-06-09.
- `[x]` External data intake checklist and provider manifest template added: `docs/external_data_intake_checklist.md`, `data/reference/external_data_manifest_template.csv`.
- `[x]` External data intake checklist and provider manifest template synced to BistKA on 2026-06-10.
- `[x]` External data intake validation CLI and focused tests added: `src/data/intake_validation.py`, `tests/test_intake_validation.py`.
- `[x]` External data intake validation CLI synced to BistKA on 2026-06-10; it correctly reports missing provider files in `reports/external_intake_validation.csv`.
- `[x]` External data intake validation CLI extended with explicit path and date-window arguments.
- `[x]` External data intake validation CLI extended with Markdown report output.
- `[x]` External data intake Markdown report synced and verified on BistKA on 2026-06-10; it correctly reports missing provider files in `reports/external_intake_validation.md`.
- `[x]` Comprehensive Beamer presentation drafted locally and synced to HPC: `final_project_beamer_100_pages.tex`.
- `[x]` Comprehensive Beamer presentation compiled locally: `final_project_beamer_100_pages.pdf`.
- `[x]` Comprehensive Beamer presentation refreshed on 2026-06-28 with explicit introduction, literature review, methodology, discussion, conclusion, and reference sections; local PDF verification shows 109 pages.
- `[x]` Final pilot archive created on HPC: `final_archive/20260530_final_project_pilot.tar.gz`.
- `[x]` Updated final pilot archive with walk-forward, ablation, and regime/stress-test artifacts: `final_archive/20260531_final_project_pilot.tar.gz`.
- `[x]` Updated final pilot archive with SET market-context artifacts: `final_archive/20260531_final_project_pilot_with_set_context.tar.gz`.
- `[x]` Updated final pilot archive with sector-context artifacts: `final_archive/20260531_final_project_pilot_with_sector_context.tar.gz`.
- `[x]` Updated final pilot archive with macro-proxy artifacts: `final_archive/20260531_final_project_pilot_with_macro_context.tar.gz`.
- `[x]` Updated final pilot archive with fundamentals artifacts: `final_archive/20260531_final_project_pilot_with_fundamentals.tar.gz`.
- `[x]` Updated final pilot archive with sentiment-scaffold artifacts: `final_archive/20260531_final_project_pilot_with_sentiment_scaffold.tar.gz`.
- `[x]` Updated final pilot archive with official-macro-scaffold artifacts: `final_archive/20260531_final_project_pilot_with_official_macro_scaffold.tar.gz`.
- `[x]` Updated final pilot archive with sector-index source probe artifacts: `final_archive/20260531_final_project_pilot_with_sector_index_probe.tar.gz`.
- `[x]` Updated final pilot archive with official macro CSV importer artifacts: `final_archive/20260531_final_project_pilot_with_official_macro_csv_import.tar.gz`.
- `[x]` Updated final pilot archive with historical sentiment CSV importer artifacts: `final_archive/20260531_final_project_pilot_with_sentiment_csv_import.tar.gz`.
- `[x]` Updated final pilot archive with ticker-universe CSV support: `final_archive/20260531_final_project_pilot_with_ticker_universe_csv.tar.gz`.
- `[x]` Latest file-separation snapshot on HPC: `_file_separation/20260601_100216`.
- `[!]` Real-OHLCV comparison job `2854` is invalid because the old training entrypoint regenerated synthetic data into real config paths; use corrected job `2855`.
- `[!]` Real OHLCV starter data, configurable ticker-universe loading, SET index context, pilot sector mapping, daily macro proxies, Yahoo statement fundamentals, sentiment merge/import scaffolding, and a structurally complete revised BOT history exist, but broad sector indices, point-in-time official macro vintages, licensed fundamentals, and historical sentiment source data are still incomplete.

## Phase 1: Foundation And Repository Setup

- `[x]` Create repository-style folder structure.
- `[x]` Add `README.md`.
- `[x]` Add `requirements.txt`.
- `[x]` Add `environment.yml`.
- `[x]` Add base configs: `config/default.yaml`, `config/debug.yaml`, `config/ppo_technical.yaml`.
- `[x]` Add source package folders under `src/`.
- `[x]` Add tests folder.
- `[x]` Add HPC notes and SLURM templates.
- `[x]` Upload project to BistKA.
- `[x]` Separate uploaded files from pre-existing/generated files on HPC with `_file_separation/latest`.

## Phase 2: Data Manifest And Pilot Data

- `[x]` Add `data/data_manifest.csv`.
- `[x]` Add `docs/data_sources.md`.
- `[x]` Implement deterministic synthetic price generator.
- `[x]` Generate synthetic pilot raw prices on HPC.
- `[x]` Generate synthetic pilot feature table on HPC.
- `[x]` Add validation so stale pilot feature files are regenerated when config ticker/date/column coverage changes.
- `[~]` Collect real SET50/SET100 OHLCV data; starter Yahoo Finance download completed for 5 `.BK` tickers, and the ingesters can now load a broader ticker list from CSV once a curated/licensed universe file is available.
- `[~]` Collect SET index and sector index data; SET index collected with Yahoo symbol `^SET.BK`, and the sector-index candidate probe found only banking symbol `^BANK`, so a complete sector-index source is still pending.
- `[x]` Collect daily macro proxy data from Yahoo Finance.
- `[~]` Collect official real macro data with release-date alignment; the official 2000–2026 BOT full-history export is now preserved and the 2020–2024 window is structurally complete, but it is a current revised vintage rather than point-in-time history.
- `[~]` Collect real news/sentiment source data; Yahoo latest-news probe works but has no 2021-2024 overlap, and a historical CSV import path is implemented locally.
- `[x]` Create data-quality notebook: `notebooks/data_quality_overview.ipynb`.
- `[x]` Add missing value and coverage reports for real data.

## Phase 3: Feature Engineering

- `[x]` Implement technical indicators.
- `[x]` Add returns: 1-day, 5-day, 20-day.
- `[x]` Add rolling volatility.
- `[x]` Add moving-average ratios.
- `[x]` Add RSI.
- `[x]` Add MACD.
- `[x]` Add Bollinger z-score.
- `[x]` Add volume ratio.
- `[x]` Include synthetic market return, macro change, and sentiment score placeholders.
- `[x]` Add ATR.
- `[~]` Add sector-relative features; the isolated V3 active-member/date-aware implementation and tests are complete, but licensed broad-universe bars and trading-status coverage are still required before materializing model-ready sector features.
- `[x]` Add daily macro proxy features.
- `[~]` Add official release-aligned macro features; an explicitly exploratory revised-history table is built and checksum-validated with no future scheduled-release joins, but historical vintage snapshots are still required for causal modeling.
- `[x]` Add Yahoo annual/quarterly statement fundamentals with reporting lag.
- `[~]` Add real sentiment embeddings or scores; daily extraction, historical CSV import, and merge scaffolding are implemented, but a historical licensed/news source is still needed.
- `[x]` Add train/validation/test split utilities.
- `[x]` Wire train/validation/test splits into training and baseline evaluation entrypoints.
- `[x]` Add leakage checks for real mixed-frequency data.

## Phase 4: Trading Environment And Baselines

- `[x]` Implement Gymnasium-compatible `ThaiStockTradingEnv`.
- `[x]` Continuous long-only action vector.
- `[x]` Portfolio accounting.
- `[x]` Transaction cost and turnover handling.
- `[x]` Reward with return, turnover penalty, and drawdown penalty.
- `[x]` Stable observation shape.
- `[x]` Info dict includes portfolio value, return, turnover, drawdown, weights, and cash weight.
- `[x]` Add environment tests.
- `[x]` Implement equal-weight baseline.
- `[x]` Implement random baseline.
- `[x]` Implement momentum baseline.
- `[x]` Implement buy-and-hold per ticker baseline.
- `[x]` Implement moving-average crossover baseline.
- `[x]` Implement mean-variance baseline.

## Phase 5: PPO Technical Agent

- `[x]` Integrate Stable-Baselines3 PPO.
- `[x]` Run debug PPO job on BistKA.
- `[x]` Run technical PPO job on BistKA.
- `[x]` Save PPO model.
- `[x]` Save PPO equity curve.
- `[x]` Save PPO metrics.
- `[x]` Save PPO action weights.
- `[x]` Save PPO action summary.
- `[x]` Save TensorBoard logs.
- `[x]` Compare PPO against baselines for latest verified run.
- `[x]` Latest verified run: `/lustrefs/project/25sfcs03/drl_thai_stock/results/run_2850`.
- `[x]` Add checkpoint callbacks during training.
- `[x]` Add action distribution plots via `src/evaluation/plot_results.py`.
- `[x]` Add drawdown plots via `src/evaluation/plot_results.py`.
- `[x]` Add turnover plots via `src/evaluation/plot_results.py`.

## Phase 6: Algorithm Comparison

- `[x]` Refactor training script to support multiple Stable-Baselines3 algorithms.
- `[x]` Add support paths for PPO, A2C, DDPG, TD3, and SAC.
- `[x]` Update comparison utility to aggregate multiple model metric files.
- `[x]` Add `slurm/algorithm_compare.sbatch`.
- `[x]` Upload and run `slurm/algorithm_compare.sbatch` on HPC.
- `[x]` Verify A2C run on HPC.
- `[x]` Compare PPO vs A2C vs baselines.
- `[x]` Run split-aware PPO vs A2C vs baselines validation comparison on HPC.
- `[x]` Decide whether DDPG, TD3, and SAC are worth running on the current environment: defer until real data and out-of-sample splits are active.

## Phase 7: Hyperparameter Search

- `[x]` Add initial Optuna/job-array SLURM template.
- `[x]` Convert Optuna trial runner to tune real PPO/A2C hyperparameters.
- `[x]` Add search space for learning rate, gamma, GAE lambda, clip range, entropy coefficient, rollout length, and batch size.
- `[x]` Add `config/optuna_search.yaml` for real-OHLCV PPO/A2C search.
- `[x]` Run small sanity search: SLURM array job `2856`, output `results/optuna_sanity_2856`.
- `[x]` Run HPC job array: replacement job `2863`, output `results/optuna_search_fixed_2863`.
- `[x]` Aggregate hyperparameter search results: `results/optuna_search_fixed_2863/trial_results.csv`.
- `[x]` Promote best Optuna PPO parameters into a dedicated config and run longer validation job.

## Phase 8: Multi-Source Features And Ablations

- `[~]` Synthetic placeholders exist for macro and sentiment.
- `[~]` Build real sentiment extraction input dataset; Yahoo latest-news probe produced `data/raw/news_yahoo_latest.csv` with no historical overlap, and `src/data/ingest_sentiment_csv.py` can normalize a user-provided historical export.
- `[~]` Run WangchanBERTa embedding or sentiment extraction on GPU; deterministic sentiment scorer is verified as a pipeline placeholder, GPU transformer extraction still pending.
- `[~]` Merge real sentiment features by date/ticker; no-lookahead merge scaffold is verified, but merged 2021-2024 sentiment values are zero until a historical news/sentiment CSV is provided.
- `[x]` Merge daily macro proxy features by no-lookahead forward fill.
- `[~]` Merge official real macro features by release date; the revised full-history BOT table now produces five populated exploratory features with no future scheduled-date joins, but point-in-time vintage values are still required before causal modeling.
- `[x]` Merge Yahoo annual/quarterly statement fundamentals with reporting lag.
- `[~]` Create feature-group configs: returns-only, technical, technical+context, index, sector, macro-proxy, fundamentals, sentiment-scaffold, and official-macro-scaffold configs are added and verified; licensed fundamentals, point-in-time official macro vintages, historical sentiment, and an all-real-feature release still depend on missing external data.
- `[x]` Run ablation pilot experiments: SLURM array job `2871`.
- `[x]` Write pilot ablation metrics: `results/ablation_pilot_2871/aggregate/ablation_metrics.csv`.

## Phase 9: Walk-Forward And Regime Testing

- `[x]` Implement walk-forward window config.
- `[x]` Add training/evaluation split support to environment or data loader.
- `[x]` Run one job per walk-forward window; pilot SLURM array job `2869` completed for windows 0 and 1.
- `[x]` Aggregate out-of-sample equity curves; output `results/walk_forward_pilot_2869/aggregate/walk_forward_test_equity_curves.csv`.
- `[x]` Compute pilot walk-forward metrics; output `results/walk_forward_pilot_2869/aggregate/walk_forward_policy_summary.csv`.
- `[x]` Define COVID/crisis period slices; acute 2020 COVID crash is marked unavailable because the starter real-OHLCV file begins in 2021.
- `[x]` Run regime/stress tests: `results/regime_tests_real_ohlcv_20260531`.

## Phase 10: Reporting And Final Artifacts

- `[x]` Main implementation plan exists: `implementation_plan.md`, `.tex`, `.pdf`.
- `[x]` Literature review exists: `literature_review/literature_review.md`, `.tex`, `.pdf`.
- `[x]` HPC guide exists.
- `[x]` SLURM guide exists.
- `[x]` Add final result table from synthetic algorithm comparison pilot.
- `[x]` Add equity curve figure generator.
- `[x]` Add drawdown figure generator.
- `[x]` Add action distribution figure generator.
- `[x]` Add ablation bar chart: `results/ablation_pilot_2871/aggregate/ablation_ppo_sharpe.png`.
- `[x]` Add final methodology/results writeup.
- `[x]` Add final methodology/results LaTeX report: `final_methodology_results.tex`.
- `[x]` Archive final config, logs, metrics, and model summaries.

## Latest Verified Results

Latest verified real-OHLCV split-aware algorithm comparison run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/real_ohlcv_compare_2855
```

Job `2855` completed on BistKA with an empty error log and produced PPO/A2C models, checkpoints, baseline comparisons, comparison summaries, action summaries, and figures.

Real OHLCV split used by `real_ohlcv_compare_2855`:

| split | start_date | end_date | rows | unique_dates | tickers |
| --- | --- | --- | ---: | ---: | ---: |
| train | 2021-01-04 | 2023-05-29 | 2900 | 580 | 5 |
| validation | 2023-05-30 | 2024-03-12 | 970 | 194 | 5 |
| test | 2024-03-13 | 2024-12-30 | 970 | 194 | 5 |

Main real-OHLCV validation comparison from `real_ohlcv_compare_2855`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold_PTT.BK | 0.043523 | 0.067653 | 0.405480 | -0.103448 | 1043523.041075 |
| buy_hold_ADVANC.BK | 0.009999 | 0.015405 | 0.097452 | -0.098919 | 1009998.557967 |
| equal_weight | -0.030573 | -0.046591 | -0.416554 | -0.103240 | 969426.916197 |
| a2c | -0.038061 | -0.057884 | -0.434028 | -0.120042 | 961938.712210 |
| ppo | -0.035900 | -0.054629 | -0.439532 | -0.066219 | 964100.020195 |
| buy_hold_KBANK.BK | -0.063331 | -0.095643 | -0.517619 | -0.125000 | 936669.309842 |
| buy_hold_AOT.BK | -0.077056 | -0.115925 | -0.569733 | -0.201365 | 922944.160998 |
| buy_hold_CPALL.BK | -0.093831 | -0.140495 | -0.658999 | -0.224335 | 906169.402777 |
| mean_variance | -0.099682 | -0.149008 | -1.097376 | -0.166737 | 900318.191064 |
| ma_crossover | -0.130706 | -0.193648 | -1.581191 | -0.178892 | 869294.229253 |
| random | -0.150932 | -0.222296 | -1.802937 | -0.191240 | 849068.332576 |
| momentum | -0.186758 | -0.272144 | -1.815650 | -0.216477 | 813242.480998 |

Invalidated run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/real_ohlcv_compare_2854
```

Run `2854` should not be used because the pre-fix training entrypoint regenerated synthetic data into the real config paths.

Latest verified real-OHLCV Optuna sanity run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/optuna_sanity_2856
```

Job `2856` ran two short 1000-timestep array tasks through SLURM:

| trial_id | algorithm | objective_sharpe | cumulative_return | max_drawdown |
| ---: | --- | ---: | ---: | ---: |
| 0 | ppo | -1.397044 | -0.003183 | -0.004519 |
| 1 | a2c | -2.325976 | -0.002303 | -0.002564 |

Invalidated Optuna search run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/optuna_search_2858
```

Job `2858` completed, but should not be used as a hyperparameter search because the pre-fix sampler produced identical sampled parameters for repeated PPO/A2C trial numbers.

Latest verified real-OHLCV Optuna search run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/optuna_search_fixed_2863
```

Job `2863` completed five 4000-timestep search tasks and wrote `trial_results.csv`.

| trial_id | algorithm | objective_sharpe | cumulative_return | max_drawdown | learning_rate | gamma | n_steps |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | ppo | 0.279954 | 0.020408 | -0.068810 | 0.000389 | 0.98 | 256 |
| 0 | ppo | -0.305640 | -0.002649 | -0.008809 | 0.000017 | 0.90 | 512 |
| 1 | a2c | -0.519583 | -0.042686 | -0.127149 | 0.001210 | 0.99 | 256 |
| 2 | ppo | -1.079920 | -0.088712 | -0.115319 | 0.002160 | 0.95 | 256 |
| 3 | a2c | -1.708120 | -0.003138 | -0.004297 | 0.000029 | 0.90 | 128 |

Longer best-parameter PPO validation run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/best_ppo_real_ohlcv_2868
```

Job `2868` used `config/best_ppo_real_ohlcv.yaml` for 20000 timesteps. The error log was empty, but validation performance did not improve over the short Optuna trial:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| ppo | -0.030269 | -0.046132 | -0.403028 | -0.099395 | 969730.884751 |

Latest verified real-OHLCV walk-forward pilot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/walk_forward_pilot_2869
```

SLURM array job `2869` completed one short 1000-timestep PPO training/evaluation task per walk-forward window. Both error logs were empty:

- `logs/walk_forward_2869_0.err`
- `logs/walk_forward_2869_1.err`

Aggregated outputs:

- `results/walk_forward_pilot_2869/aggregate/walk_forward_all_metrics.csv`
- `results/walk_forward_pilot_2869/aggregate/walk_forward_policy_summary.csv`
- `results/walk_forward_pilot_2869/aggregate/walk_forward_test_equity_curves.csv`

Pilot test-window policy summary:

| policy | windows | mean_cumulative_return | mean_annualized_return | mean_sharpe | mean_max_drawdown | mean_final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| buy_hold_ADVANC.BK | 2 | 0.083927 | 0.281661 | 1.467928 | -0.064073 | 1083926.536029 |
| buy_hold_KBANK.BK | 2 | 0.064203 | 0.202352 | 1.157021 | -0.096110 | 1064202.767969 |
| buy_hold_PTT.BK | 2 | 0.040690 | 0.111308 | 0.672495 | -0.081828 | 1040690.202797 |
| equal_weight | 2 | 0.021133 | 0.066667 | 0.633491 | -0.068208 | 1021133.458705 |
| ppo | 2 | 0.004260 | 0.011669 | 0.057644 | -0.026071 | 1004259.896894 |

Latest verified real-OHLCV ablation pilot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/ablation_pilot_2871
```

SLURM array job `2871` completed three short 1000-timestep PPO ablation tasks:

- `config/ablation_returns_real_ohlcv.yaml`
- `config/ablation_technical_real_ohlcv.yaml`
- `config/ablation_technical_context_real_ohlcv.yaml`

All three error logs were empty:

- `logs/ablation_2871_0.err`
- `logs/ablation_2871_1.err`
- `logs/ablation_2871_2.err`

Aggregated outputs:

- `results/ablation_pilot_2871/aggregate/ablation_metrics.csv`
- `results/ablation_pilot_2871/aggregate/ablation_best_policy_summary.csv`
- `results/ablation_pilot_2871/aggregate/ablation_ppo_summary.csv`
- `results/ablation_pilot_2871/aggregate/ablation_ppo_sharpe.png`

PPO ablation summary:

| feature_group | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| ablation_returns_real_ohlcv | -0.010482 | -0.016061 | -0.453371 | -0.040127 | 989517.774541 |
| ablation_technical_context_real_ohlcv | -0.055886 | -0.084574 | -0.823513 | -0.099160 | 944114.266259 |
| ablation_technical_real_ohlcv | -0.078913 | -0.118657 | -1.611158 | -0.109727 | 921086.783720 |

The best policy in each pilot ablation comparison was still `buy_hold_PTT.BK` with validation Sharpe `0.405480`, so these short ablation runs are implementation checks rather than evidence that PPO is competitive yet.

Latest verified real-OHLCV regime/stress test:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/regime_tests_real_ohlcv_20260531
```

The stress-test runner evaluated baselines plus the saved PPO/A2C models from `results/real_ohlcv_compare_2855` across named slices and two auto-selected 63-trading-date high-volatility windows. It also records that the acute 2020 COVID crash cannot be evaluated from the current starter data because the OHLCV file begins on 2021-01-04.

Outputs:

- `results/regime_tests_real_ohlcv_20260531/regime_slices.csv`
- `results/regime_tests_real_ohlcv_20260531/regime_metrics.csv`
- `results/regime_tests_real_ohlcv_20260531/regime_equity_curves.csv`
- `results/regime_tests_real_ohlcv_20260531/regime_summary.md`

Best policy by evaluated regime:

| regime | policy | cumulative_return | annualized_return | sharpe | max_drawdown |
| --- | --- | ---: | ---: | ---: | ---: |
| covid_recovery_2021 | buy_hold_ADVANC.BK | 0.377423 | 0.465851 | 2.375753 | -0.061453 |
| high_volatility_1_2021-01-28_2021-05-06 | buy_hold_ADVANC.BK | -0.016542 | -0.119601 | -0.735410 | -0.055866 |
| high_volatility_2_2021-06-01_2021-09-01 | a2c | 0.093690 | 0.981571 | 7.220885 | -0.027634 |
| inflation_hike_drawdown_2022 | buy_hold_AOT.BK | 0.160483 | 0.194535 | 1.366575 | -0.047458 |
| test_period | buy_hold_ADVANC.BK | 0.483925 | 0.833957 | 3.681822 | -0.074324 |
| validation_period | buy_hold_PTT.BK | 0.043523 | 0.067653 | 0.405480 | -0.103448 |

Latest verified SET market-context feature pilot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/real_ohlcv_market_pilot_20260531
```

The market-context pipeline uses Yahoo Finance symbol `^SET.BK` to collect the SET index, then merges SET-derived features into the five-stock OHLCV table. The obvious Yahoo Finance variants probed for SET50/SET100 did not return usable rows in the HPC yfinance check, so sector/SET50/SET100 source work remains open.

Data artifacts:

- `data/raw/prices_market_indices.csv`: 965 SET index rows, 2021-01-04 to 2024-12-30, no missing values.
- `data/processed/features_real_ohlcv_market.parquet`: 4,840 stock rows, 26 columns.
- `reports/data_quality_market/real_ohlcv_data_quality.md`: complete five-ticker panel coverage and zero missing values in the active market-context table.

Added market-context columns:

- `set_return_1d`
- `set_return_5d`
- `set_return_20d`
- `set_volatility_20d`
- `set_ma_ratio_20`

Short 1000-timestep validation comparison using `config/real_ohlcv_market.yaml`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold_PTT.BK | 0.043523 | 0.067653 | 0.405480 | -0.103448 | 1043523.041075 |
| buy_hold_ADVANC.BK | 0.009999 | 0.015405 | 0.097452 | -0.098919 | 1009998.557967 |
| equal_weight | -0.030573 | -0.046591 | -0.416554 | -0.103240 | 969426.916197 |
| ppo | -0.054013 | -0.081783 | -0.952524 | -0.104711 | 945986.972584 |

Latest verified sector-context feature pilot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/real_ohlcv_sector_pilot_20260531
```

The sector-context pipeline uses `data/reference/sector_mapping_thai_pilot.csv`, a static five-ticker mapping from SET public listed-company and constituent classifications. It is a pilot fallback because the Yahoo SET50/SET100 and sector-index candidates probed from HPC did not return reliable history.

Sector data artifacts:

- `data/reference/sector_mapping_thai_pilot.csv`: ADVANC.BK, AOT.BK, CPALL.BK, KBANK.BK, and PTT.BK sector labels.
- `data/processed/features_real_ohlcv_sector.parquet`: 4,840 stock rows, 38 columns.
- `reports/data_quality_sector/real_ohlcv_data_quality.md`: complete five-ticker panel coverage and zero missing values.

Latest reproducible sector-index source probe:

```text
python -m src.data.probe_sector_indices --config config/real_ohlcv_sector.yaml
```

The probe wrote `data/raw/sector_index_yahoo_probe.csv` on HPC and tested 139 Yahoo Finance sector-code candidates. It found one usable sector index, banking symbol `^BANK`, with 1,004 rows from 2021-01-04 to 2024-12-30. The other 138 candidates failed, so `data/raw/prices_sector_indices_yahoo.csv` is not broad enough to replace the static pilot mapping. A tracked summary is in `docs/sector_index_probe.md`.

Short 1000-timestep validation comparison using `config/real_ohlcv_sector.yaml`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold_PTT.BK | 0.043523 | 0.067653 | 0.405480 | -0.103448 | 1043523.041075 |
| buy_hold_ADVANC.BK | 0.009999 | 0.015405 | 0.097452 | -0.098919 | 1009998.557967 |
| equal_weight | -0.030573 | -0.046591 | -0.416554 | -0.103240 | 969426.916197 |
| ppo | -0.031097 | -0.047383 | -0.626349 | -0.068484 | 968902.974943 |

The sector-context PPO pilot improves over the SET-market-context PPO pilot on cumulative return, Sharpe, and max drawdown, but it still does not beat the PTT buy-and-hold baseline.

Latest verified macro-proxy feature pilot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/real_ohlcv_macro_pilot_20260531
```

The macro-proxy pipeline uses Yahoo Finance daily series for USD/THB, Brent crude, WTI crude, gold, and the U.S. 10-year yield. These are liquid market proxies, not official macroeconomic release-date series. The merge uses forward fill from each macro proxy's latest available observation to each Thai stock trading date, avoiding use of future observations.

Macro proxy artifacts:

- `data/raw/prices_macro_yahoo.csv`: 5,059 rows across `usdthb`, `brent`, `wti`, `gold`, and `us10y`.
- `data/processed/features_real_ohlcv_macro.parquet`: 4,840 stock rows, 68 columns.
- `reports/data_quality_macro/real_ohlcv_data_quality.md`: complete five-ticker panel coverage and zero missing values.

Short 1000-timestep validation comparison using `config/real_ohlcv_macro.yaml`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold_PTT.BK | 0.043523 | 0.067653 | 0.405480 | -0.103448 | 1043523.041075 |
| buy_hold_ADVANC.BK | 0.009999 | 0.015405 | 0.097452 | -0.098919 | 1009998.557967 |
| ppo | -0.022360 | -0.034152 | -0.344318 | -0.085930 | 977639.781729 |
| equal_weight | -0.030573 | -0.046591 | -0.416554 | -0.103240 | 969426.916197 |

The macro-proxy PPO pilot improves over the sector-context PPO pilot and beats equal weight on this short validation run, but it still does not beat the PTT or ADVANC buy-and-hold baselines.

Latest verified fundamentals feature pilot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/real_ohlcv_fundamentals_pilot_20260531
```

The fundamentals pipeline uses Yahoo Finance annual and quarterly financial statements for the five starter tickers. Quarterly statements are preferred when available for a duplicate ticker/period/metric, and annual statements provide older fallback coverage. Features are merged only after a 60-day reporting lag.

Fundamentals artifacts:

- `data/raw/fundamentals_yahoo_quarterly.csv`: 8,701 statement rows across 5 tickers and 13 period ends.
- `data/processed/features_real_ohlcv_fundamentals.parquet`: 4,840 stock rows, 82 columns.
- `reports/data_quality_fundamentals/real_ohlcv_data_quality.md`: complete five-ticker panel coverage; numeric fundamental features are zero-filled before the first lagged report, while `period_end`/`effective_date` are missing for 27.7% of rows before coverage begins.

Short 1000-timestep validation comparison using `config/real_ohlcv_fundamentals.yaml`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold_PTT.BK | 0.043523 | 0.067653 | 0.405480 | -0.103448 | 1043523.041075 |
| buy_hold_ADVANC.BK | 0.009999 | 0.015405 | 0.097452 | -0.098919 | 1009998.557967 |
| equal_weight | -0.030573 | -0.046591 | -0.416554 | -0.103240 | 969426.916197 |
| ppo | -0.025996 | -0.039666 | -0.416967 | -0.067777 | 974003.500341 |

The fundamentals PPO pilot has lower drawdown than equal weight and similar Sharpe, but it still does not beat the PTT or ADVANC buy-and-hold baselines. It also underperforms the macro-proxy-only pilot, so fundamentals need a wider licensed history before strong conclusions.

Latest real-OHLCV data-quality report:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/reports/data_quality/real_ohlcv_data_quality.md
```

The report shows 968 unique trading dates per ticker, 0 missing panel dates for each of the five `.BK` tickers, and 0 missing values across the active feature columns.

Final pilot archives:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260530_final_project_pilot.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_set_context.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_sector_context.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_macro_context.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_fundamentals.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_sentiment_scaffold.tar.gz
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_official_macro_scaffold.tar.gz
```

```text
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_sector_index_probe.tar.gz
```

```text
/lustrefs/project/25sfcs03/drl_thai_stock/final_archive/20260531_final_project_pilot_with_official_macro_csv_import.tar.gz
```

Latest archive size: 236 MB. It contains the final writeups, configs, source code, tests, real OHLCV data, SET index data, sector-index Yahoo probe output, usable banking sector-index probe data, pilot sector mapping, macro proxy data, BOT official macro source probe data, the official macro historical CSV importer, Yahoo statement fundamentals, Yahoo latest-news probe data, market-context, sector-context, macro-proxy, fundamentals, sentiment-scaffold, and official-macro-scaffold features, data-quality reports, comparison summaries, Optuna summary, walk-forward aggregates, ablation aggregates, regime/stress-test outputs, selected figures, and relevant run logs.

Latest HPC file-separation snapshot:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/_file_separation/20260531_160247
```

`uploaded_current/` contains the files uploaded in the latest pass, while `preexisting_reference/generated_file_index.txt` records generated and previously present data/result artifacts.

Latest verified split-aware algorithm comparison run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/algo_compare_2853
```

Job `2853` completed on BistKA with an empty error log and produced:

- `ppo_model.zip`, `ppo_equity_curve.csv`, `ppo_actions.csv`, `ppo_metrics.csv`
- `a2c_model.zip`, `a2c_equity_curve.csv`, `a2c_actions.csv`, `a2c_metrics.csv`
- checkpoint files under `checkpoints/ppo/` and `checkpoints/a2c/` at 2k-step intervals
- `baselines/baseline_equity_curves.csv`, `baselines/baselines_metrics.csv`
- `comparison_metrics.csv`, `comparison_summary.md`, `action_summary.csv`, `ppo_action_summary.csv`
- `split_summary.csv`
- figures under `figures/`: `equity_curves.png`, `drawdowns.png`, `turnover.png`, `action_mean_weights.png`

Chronological split used by `algo_compare_2853`:

| split | start_date | end_date | rows | unique_dates | tickers |
| --- | --- | --- | ---: | ---: | ---: |
| train | 2021-01-01 | 2023-05-25 | 3125 | 625 | 5 |
| validation | 2023-05-26 | 2024-03-13 | 1045 | 209 | 5 |
| test | 2024-03-14 | 2024-12-31 | 1045 | 209 | 5 |

Main validation comparison from `algo_compare_2853`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold_KBANK.BK | 0.580296 | 0.904531 | 3.218974 | -0.143165 | 1580295.743752 |
| ma_crossover | 0.257937 | 0.381344 | 1.880703 | -0.091600 | 1257936.712797 |
| equal_weight | 0.152812 | 0.221644 | 1.397638 | -0.095300 | 1152811.724538 |
| a2c | 0.167278 | 0.243282 | 1.372647 | -0.103622 | 1167278.283851 |
| mean_variance | 0.122426 | 0.176558 | 0.860456 | -0.109790 | 1122426.235382 |
| buy_hold_PTT.BK | 0.078909 | 0.112851 | 0.524486 | -0.151637 | 1078909.487165 |
| random | 0.053055 | 0.075491 | 0.457392 | -0.110405 | 1053054.552875 |
| buy_hold_ADVANC.BK | 0.090772 | 0.130115 | 0.428325 | -0.159049 | 1090772.121175 |
| buy_hold_CPALL.BK | 0.015603 | 0.022035 | 0.084316 | -0.224856 | 1015602.576445 |
| buy_hold_AOT.BK | 0.000795 | 0.001119 | 0.005067 | -0.182746 | 1000794.673700 |
| ppo | -0.012888 | -0.018096 | -0.108208 | -0.100581 | 987112.489101 |
| momentum | -0.131968 | -0.180650 | -0.900621 | -0.152156 | 868032.024449 |

Previous full-period synthetic comparison:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/algo_compare_2852
```

Previous verified PPO-only run:

```text
/lustrefs/project/25sfcs03/drl_thai_stock/results/run_2850
```

Run `2850` used the 5-ticker synthetic technical config:

- `ADVANC.BK`
- `AOT.BK`
- `CPALL.BK`
- `KBANK.BK`
- `PTT.BK`

Feature period:

```text
2021-01-01 to 2024-12-31
```

Main comparison from `run_2850`:

| policy | cumulative_return | annualized_return | sharpe | max_drawdown | final_portfolio_value |
| --- | ---: | ---: | ---: | ---: | ---: |
| equal_weight | 1.359177 | 0.238027 | 1.438354 | -0.145711 | 2359177.198539 |
| ppo | 0.529157 | 0.111438 | 0.577816 | -0.200052 | 1529156.907643 |
| random | 0.277048 | 0.062725 | 0.358815 | -0.215310 | 1277047.942745 |
| momentum | -0.015674 | -0.003922 | -0.018431 | -0.336980 | 984326.057598 |

## Current Blockers

- `[!]` The live V2 five-algorithm screening stage is `READY` on the verified storage-safe release. A fresh 26 July execution window passed queue, credit, write, runtime, and release checks but left only 0.308 GiB of modeled personal-group soft-quota margin, below the required 1 GiB buffer. The full 150-trial screening remains unsubmitted.
- `[!]` New project outputs inherit personal Unix group `s00658`; its soft-quota grace caused job `3542` to fail even though the project-ID quota remained healthy. Project-group ownership/SGID support or a personal-group quota increase remains the durable fix.
- `[!]` The planned feature-ablation scope requires readiness-certified observed macro and fundamental tables, or a formal preregistration amendment before test access.
- `[!]` Full SET50/SET100 conclusions are still blocked by licensed historical OHLCV and trading status for the 138-ticker acquisition union, a final investability certification and locked V3 protocol, an untouched post-2024 holdout, historical news/sentiment, licensed fundamentals, and point-in-time macro vintages. Official point-in-time constituent/sector history and the isolated V3 membership-mask mechanics are complete for 2021–2024; the revised BOT macro history remains structural/exploratory only.

## Immediate Next Actions

1. Obtain at least 743,140,039 bytes (0.692 GiB) of additional personal-group soft headroom through safe reproducible-cache cleanup, a quota increase, or project-group/SGID ownership support; do not delete accepted research evidence.
2. Open another screening window and immediately recapture quota, credit, partitions, queue, deployed-release identity, and the checksum-bound direct-child write probe.
3. Run `scripts.prepare_screening_execution_window`; require a sealed, checksum-bound `authorized: true` receipt with at least 1 GiB of group soft-quota margin and at least 120 seconds of remaining TTL.
4. Only then render and inspect the single five-element, `%2`-concurrency full-screening array through the storage-safe campaign spec; submit it only with explicit operator intent, and do not pre-submit aggregation.
5. Fetch and verify all 150 validation-only manifests before ranking algorithms or rendering the next stage.
6. Acquire licensed or explicitly authorized OHLCV for all 138 tickers in `data/reference/set50_or_set100_universe.csv`; do not use that acquisition union as a static membership mask.
7. Complete the isolated V3 capsule by adding licensed trading-status/corporate-action rules, author-approving and checksum-locking the protocol, and certifying rebuilt feature-table hashes; the membership panel and mask-aware environment mechanics are already implemented and verified locally.
8. Export or license historical sentiment/news, fundamentals, and point-in-time macro vintages listed in `docs/data_sources.md`; rerun source and intake validation before feature ablation.
