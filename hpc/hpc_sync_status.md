# BistKA HPC Sync Status

Last full remote evidence: 2026-07-26

Latest connection probe: 2026-07-31
Latest connection: 2026-12-24 (results of job 5106 copied back); latest code copy: 2026-12-23 (job 5106)

Latest job check: 2026-12-24 (jobs 5106, 5107 and 5108 completed; none queued)

## 2026-11-22 Connection And Code Copy

- **Connection:** the user signed in once with the password (`s00658@hpc.jsite.me`, reachable over the VPN and as `10.205.100.101`), opening an SSH control-master session that later commands reused. No key is installed on BistKA.
- **State, read-only:** no jobs queued; every partition idle. Service hours: project `25sfcs03` 9,978.72 of 10,000 SHr left (expires 2027-02-28), personal `s00658` 496.25 of 500. Quota: home 23.66 of 50 GB, project 36.64 of 300 GB. Last job: 3624 on 2026-07-22.
- **Environment:** `/lustrefs/project/25sfcs03/envs/drl_env` has Python 3.12.13, torch 2.10.0, Stable-Baselines3 2.8.0, gymnasium 1.2.3, numpy 2.4.6 and pandas 3.0.3. The development Mac has Python 3.11.13, torch 2.15.0, SB3 2.9.2, gymnasium 1.4.0, numpy 2.2.6 and pandas 2.3.3. pandas 3.0 changes copy and string semantics, so the test suite must pass on BistKA before any training run.
- **Code copy:** commit `5c4ac24` (branch `point-in-time-universe`) was copied to the new folder `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`: a `git archive` without `data/holdout_sealed/`, plus the untracked inputs under `data/raw/extended/` (the SET100 price files, the price map, the SET50 ETF, the macro proxies and the five-stock prices). 788 files, 25 MB.
  - **Verified:** every file's SHA-256 on BistKA matched the local file. `COPY_MANIFEST.sha256` and `COPY_RECEIPT.json` sit in the folder; `sha256sum -c COPY_MANIFEST.sha256` re-checks it.
  - **Left alone:** the July deployment in `/lustrefs/project/25sfcs03/drl_thai_stock` was not changed.
- **Test jobs (operator-approved):** `slurm/test_suite_cpu.sbatch` on `compute-devel`, run from the new folder. It was copied there after the checksum check, so it is not in `COPY_MANIFEST.sha256`.
  - **Job `4406`** (58 s): pytest stopped at collection, because `scipy` and `pdfplumber` are missing from the environment. No test ran.
  - **Job `4407`** (2 min 46 s, with `--continue-on-collection-errors`): 573 passed, 60 failed, 1 skipped, 2 collection errors. 54 failures are the V3-campaign tests that also fail on the Mac. Five V2 deployment and fetch-tool tests refuse the non-July project root by design, and one LSTM-forecast test needs `scipy`. Every test of the training code passed. Report: `logs/tests_4407.txt` in the folder.
  - **Cost:** 0.14 SHr in all (project balance 9,978.58 SHr).
- **scipy installed (operator-approved):** `scipy==1.17.1`, the Mac's version, added to `/lustrefs/project/25sfcs03/envs/drl_env` with pip on the login node. A dry run showed it changed no other package; `pip check` finds no broken requirement. The package lists before and after are in `logs/drl_env_freeze_{before,after}_scipy_20261122.txt` in the new folder. It imports, and pandas' Spearman correlation gives the same value as on the Mac. `pdfplumber` is still missing; only the constituent-list ingestion needs it.
- **Job `4408`** (operator-approved, 38 s): the two test files that needed scipy, `tests/test_pit_heuristic_baselines.py` and `tests/test_pit_lstm_forecast_baseline.py`, selected with the script's new `TESTS` variable. 8 of 8 passed, as on the Mac. Project balance 9,978.57 SHr.
- **Job `4409`, training pool (operator-approved, submitted 21:00):** one job instead of about 210 array elements, as the operator asked. `slurm/walk_forward_pool.sbatch` with `POOL=slurm/pools/bistka_20261122.tasks` on `compute-long`, 32 CPUs. 210 tasks at 300k timesteps, seeds 42–46: SAC, TD3, DDPG, A2C and PPO on the five starter stocks, and the shared-weight point-in-time design. The smoke stage passed for all six setups by 21:03 and the pool started at 21:02:52. Estimate 12–13 hours, about 420 SHr.
- **Job `4409` progress, 2026-11-23:** still running with no failures, but no task had finished after 13 hours, so the estimate above was far too low.
  - **Measured speed:** each SAC worker writes about 5.1 steps per second to its replay buffer (5.07–5.44 over 10 minutes, measured with `hpc/buffer_rate.py`, which reads the processes' page tables and changes nothing in the job). At 10:10 every SAC run was about 228,000 of 300,000 steps in, so one SAC task takes about 17 hours here, against about 3 hours on the Mac.
  - **Why:** the job's 32 CPUs are 16 physical cores of an AMD EPYC 7542 (up to 2.9 GHz) with two hardware threads each, so two workers share each core. Asking for whole cores would double the billed CPUs for less than double the speed.
  - **Cost:** the job bills 44 SHr per hour, not 32, because `compute-long` charges 0.1 SHr per GB of requested memory per hour and the job asked for 128 GB (it uses about 49 GB). By 12:00 the project had used about 650 SHr in all (`sshare` raw usage); about 9,350 were left.
  - **Projection:** the first 32 SAC tasks finish at about 14:00 on 2026-11-23. With TD3 and DDPG near SAC's time and the point-in-time task at 8.5–18 hours (the Mac's 1.5–3 hours scaled by the same factor), the pool ends 67–86 hours after it started, against its 72-hour limit, using about 3,000–3,200 SHr in all. If it reaches the limit, the point-in-time tasks still running are lost and a follow-up job must finish them (about 200–600 SHr more).
  - **First tasks finished, 2026-11-23:** the first 32 SAC tasks ended between 14:03 and 14:33, each after 61,236–62,140 s of training (`timing.csv`), with no failures; each wrote its validation curves, metrics and significance tests. At 16:20 the last 3 SAC tasks ran at about 5.5 steps per second and the 29 TD3 tasks at about 8.4, so a TD3 task takes about 10 hours. With DDPG assumed close to TD3, the pool now ends 54–73 hours after its start for about 2,400–3,200 SHr; it stays inside the 72-hour limit unless a point-in-time task takes more than about 17 hours.
  - **Progress 2026-11-24 18:40:** 93 of 210 tasks done (35 SAC, 35 TD3, 23 DDPG), no failures. A DDPG task takes about 13.4 hours (12.9–13.7 h over 23 tasks), slower than TD3. The 20 point-in-time tasks started 14:18–14:57 beside the last 12 DDPG tasks (running until about 03:30 on 2026-11-25).
  - **Point-in-time speed:** PPO keeps no replay buffer, so `hpc/buffer_rate.py` cannot see its progress. The new `hpc/rollout_period.py` reads `/proc/<pid>/maps` five times a second: each of the 20 minibatch updates in a PPO iteration (n_steps 128, batch 64, 10 epochs) maps and frees about 230 MB, and a gap of about 1.2 s with no such mapping marks the collection of the next 128 steps. Over 150 s, every one of the 20 tasks ran one iteration per 11.0–13.3 s (mean 12.6 s), so 2,344 iterations (300k steps) take 7.2–8.7 hours, at the low end of the 8.5–18 hours assumed. The first point-in-time tasks finish about 22:30–23:00.
  - **Re-projection:** the pool ends about 07:00–10:00 on 2026-11-25, 11–14 hours before its limit at 21:03, for about 2,550–2,700 SHr in all. PPO (`plan_main_weekly_lstm`) and A2C are still estimates (1.7–2.7 h and 1.05–1.9 h a task). No follow-up job is needed.
- **Job `4409` completed, 2026-11-25 05:02:28:** 56.0 hours (2-08:01:44), 16 hours inside its 72-hour limit. 210 of 210 tasks done, none failed; the error log is empty; peak memory 49 GB (`sacct` MaxRSS) of 128 GB requested.
  - **Measured task times** (mean training seconds in `timing.csv`): SAC 17.2 h, DDPG 13.9 h, TD3 10.7 h, point-in-time shared design 7.5 h, PPO `plan_main_weekly_lstm` 1.1 h, A2C 0.4 h. 1,776 task-hours in all.
  - **Cost:** about 2,465 SHr (56.0 h at 44 SHr an hour). `scontrol show assoc_mgr flags=qos qos=25sfcs03` shows 149,202 of the QOS's 600,000 billing minutes used (2,487 of 10,000 SHr), so about 7,513 SHr are left.
  - **Copied to the Mac** with `rsync`, without model zips and pickles (they stay in the BistKA folder): `results/algorithm_comparison_bistka_20261122/` (140 tasks, 1,400 files), `results/walk_forward_reward_bistka_20261122/` (35 tasks, 350 files) and `results/pit_walk_forward_bistka_20261122/` (35 tasks, 315 files), into `~/drl_runs/`. A `rsync --checksum` dry run afterwards found no difference. Every task has `timing.csv` at 300,000 steps and its validation metrics, curves and significance tests.
- **Job `4411`, helper pool (operator-approved, "Submit helper job"; cancelled before it started):** submitted at 11:57 on 2026-11-23 to work the same task list backwards beside job 4409 (`slurm/pools/bistka_20261122_reverse.tasks`, `KEEP_LOCKS=1`, `SMOKE_TIMESTEPS=0`, 32 CPUs, 96 GB). It stayed pending with reason `QOSGrpCpuLimit`: the project's QOS `25sfcs03` allows 32 CPUs at once across all its jobs, and job 4409 holds all 32. Cancelled at 11:58; it never ran and cost nothing. The personal account `s00658` has its own 32-CPU QOS, but only about 496 SHr, less than the helper's projected 1,350.
- **Job `4518`, the locked point-in-time design at 300k (operator-requested, submitted 22:09 on 2026-11-25; "submit one job only"):** `sbatch --mem=80G --time=2-00:00:00 --job-name=drl_pool_cap --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261125.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`. It ran on `bistka-compute-01` with 32 CPUs. 35 tasks, `pit_plan_weekly_lstm_shared_cashcap` at 300k timesteps, seeds 42–46, folds 2016–2022. Before submission, the SHA-256 of `config/pit_walk_forward_experiment.yaml`, `scripts/run_pit_walk_forward.py`, `src/envs/point_in_time_env.py`, `src/data/point_in_time_panel.py`, `slurm/walk_forward_pool.sbatch` and `scripts/run_task_pool.sh` matched the clone at `b6cfd81`. Balance before: 149,202 of 600,000 billing minutes used (7,513 SHr left). The job bills 40 SHr an hour (32 CPUs + 0.1 × 80 GB). The smoke stage (one task at 3,000 steps) passed at 22:11:12, and 32 of the 35 tasks started at once.
  - **Finished** at 09:23 on 2026-11-26 (`COMPLETED`, 11 h 14 min, peak memory about 32 GiB of the 80 GB requested), with no errors and all 35 tasks at 300,000 steps. With 32 tasks at once each took 8.9 hours; the last three, with the other CPUs idle, took 2.3 hours.
  - **Cost:** 450 SHr (11.24 h at 40 SHr an hour). `scontrol show assoc_mgr flags=qos qos=25sfcs03` shows 176,178 of 600,000 billing minutes used, so about 7,064 SHr are left.
  - **Copied to the Mac** with `rsync`, model files included (31 MB, 350 files; the ensemble needs the 35 `ppo_model.zip`), into `~/drl_runs/pit_walk_forward_cash_cap_bistka_20261125/`, with `logs/pool_4518.out` as `pool_4518.out`. A `rsync --checksum` dry run afterwards found no difference. Analysis: [report](../docs/cash_cap_5seeds_300k_20261126.md).
- **Job `4528`, source ablation on the locked point-in-time design (operator-requested, submitted 23:11 on 2026-11-26; "continue the main progress, submit one job overnight"):** `sbatch --mem=80G --time=2-00:00:00 --job-name=drl_pool_src --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261126.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`, on `bistka-compute-01` with 32 CPUs. The user signed in again in the Terminal panel (new control-master session). Cluster idle before submission; 176,178 of 600,000 billing minutes used (about 7,064 SHr left).
  - **Files copied first** with `rsync` over the control-master session: `config/pit_source_ablation_cashcap.yaml`, `slurm/pools/bistka_20261126.tasks` and `scripts/run_pit_walk_forward.py` (the holdout stage's optional `data.end`, default unchanged; the replaced file is in `logs/replaced_20261126/scripts/`). Afterwards the SHA-256 of 21 files (the two configs, the pool file, the runner, the pool scripts, the environments, the panel, the models, the macro and policy-rate features, and every input file the arms read) matched the clone at `f1f440a`.
  - **Tasks:** 147 at 100k timesteps, folds 2016–2022: four source arms (technical only, + policy rate, + macro proxies, + both) × seeds 42–46, and the locked design with seed 42 as a cross-platform check against the Mac.
  - **Finished** at 13:12 on 2026-11-27 (`COMPLETED`, exit 0, 14 h 01 min from 23:11:37; peak memory about 39.9 GiB of the 80 GB requested; 417.8 CPU-hours used of 448.5 allocated). The smoke stage (5 tasks at 3,000 steps) passed in two minutes; then all 147 tasks finished, none `FAILED`, and `pool_4528.err` is empty. With 32 tasks at once a task took about 3.0 hours (10,693 s for the locked design's seed 42).
  - **Cost:** 561 SHr (14.02 h at 40 SHr an hour). `scontrol show assoc_mgr flags=qos qos=25sfcs03` shows 209,818 of 600,000 billing minutes used, so about 6,503 SHr are left.
  - **Connection:** the control-master session ended at 07:22 while the job ran (the job did not need it); the user signed in again at about 16:10 and the results were checked then.
  - **Copied to the Mac** with `rsync`, model files included (1,470 files: 7 and 140 curves with their `ppo_model.zip`), into `~/drl_runs/pit_cash_cap_100k_replication_bistka_20261126/` and `~/drl_runs/pit_source_ablation_cashcap_bistka_20261126/`. The SHA-256 of every file matched BistKA's. Analysis: [report](../docs/source_ablation_20261127.md).

- **Job `4609`, leave-one-source-out on the locked point-in-time design (operator-requested, submitted 09:14 on 2026-11-28; "continue the main progress, submit one job"):** `sbatch --mem=80G --time=2-00:00:00 --job-name=drl_pool_loo --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261128.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`, running on `bistka-compute-01` with 32 CPUs. The control-master session of an earlier sign-in was still open, so no new sign-in was needed. Cluster idle before submission (no project jobs; all 128 `compute-long` CPUs idle); 209,818 of 600,000 billing minutes used (about 6,503 SHr left).
  - **Files copied first** with `rsync` over the control-master session:
    - new: `config/pit_source_loo_cashcap.yaml`, `slurm/pools/bistka_20261128.tasks` and `src/features/pit_sector_context.py`;
    - replaced: `scripts/run_pit_walk_forward.py` (the `data.sector` option), `src/models/feature_extractors.py` and `src/models/shared_asset_policy.py` (the encoder check's `temporal_encoder` option). The three old files are in `logs/replaced_20261128/`.
    - **Default unchanged:** the LSTM path is unchanged. Built with job 4528's code (`f1f440a`) and with the new code under the same seed, the shared actor's extractor had identical parameters, outputs and random-number state. So the new arms compare cleanly with job 4528's.
  - **Checked:** afterwards the SHA-256 of 44 files matched the clone at `1bf4b28`: the job's 32 Python modules (found by importing during a local run), the pool scripts, both configs, the pool file and the seven input files.
  - **Tasks:** 175 at 100k timesteps, folds 2016–2022, seeds 42–46: five arms of `config/pit_source_loo_cashcap.yaml`.
    - The arms: all five sources (technical indicators, SET50 ETF, BOT policy rate, macro proxies, dated sector), and all but the ETF, the policy rate, the macro proxies or the technical indicators (the daily return stays). All but the sector is job 4528's `pit_cashcap_src_all`.
    - Checked on the Mac first: each arm's tradable set and dates matched the locked design's on all 14 training and validation windows, and a 512-step smoke of all five arms trained and evaluated.
  - **Estimate:** about 3–3.5 hours a task with 32 at once (job 4528: 3.0 hours, observations up to 45,051 values; here up to 51,051). So about 17–19 hours, ending around 03:00–05:00 on 2026-11-29. At 40 SHr an hour that is about 700–760 SHr.
  - **Finished** at 03:43 on 2026-11-29 (`COMPLETED`, exit 0, 18 h 29 min from 09:14:26; peak memory about 41.9 GiB of the 80 GB requested; 563.0 CPU-hours used of 591.3 allocated). The smoke stage (5 tasks at 3,000 steps) passed in two minutes; then all 175 tasks finished, none `FAILED`, and `pool_4609.err` is empty. The control-master session stayed open throughout, and a check every 10 minutes from the Mac followed the job.
  - **Task times:** with 32 tasks at once a task took 3.1–3.6 hours (median 3.5). The last 15 tasks ran with no others for most of their time and took 1.1–1.5 hours, against 3.1 hours for the same arm with 32 at once. So the node finished about as many tasks an hour with 15 running as with 32: the 32 CPUs are 16 cores, and the second hyperthread of each added little. For later pools, 16 workers on 32 CPUs would likely finish at the same rate with about half the memory.
  - **Cost:** 739 SHr (18.48 h at 40 SHr an hour). `scontrol show assoc_mgr flags=qos qos=25sfcs03` shows 254,166 of 600,000 billing minutes used, so about 5,764 SHr are left.
  - **Copied to the Mac** with `rsync`, model files included (1,750 files: 175 curves with their `ppo_model.zip`, and the task logs; 12 seconds), into `~/drl_runs/pit_source_loo_cashcap_bistka_20261128/`, with `logs/pool_4609.out` and `pool_4609.err` in `~/drl_runs/logs_loo_20261129/`. The SHA-256 of every file matched BistKA's (manifest `logs_loo_20261129/bistka_4609_results.sha256`). Every model replayed its curve on the Mac to within 2.5 × 10⁻⁸. Analysis: [report](../docs/source_loo_20261129.md).

- **Job `4732`, hyperparameter sensitivity of the locked point-in-time design (operator-requested, submitted 18:11 on 2026-12-02; "submit one large job now"):** `sbatch --mem=80G --time=2-00:00:00 --job-name=drl_pool_hp --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261202.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`, running on `bistka-compute-01` with 32 CPUs. The user signed in again in the Terminal panel (the control-master session of 2026-11-28 had ended). Cluster before submission: no project jobs, 112 of 128 `compute-long` CPUs idle; 254,166 of 600,000 billing minutes used (about 5,764 SHr left).
  - **Files copied first** with `rsync` over the control-master session: new `config/pit_hyperparameter_cashcap.yaml` and `slurm/pools/bistka_20261202.tasks`, and `config/pit_walk_forward_experiment.yaml`, which the job does not read and which was already identical (unchanged since the copy checked for job 4518 at `b6cfd81`). No code changed since job 4609.
  - **Checked:** afterwards the SHA-256 of 44 files matched the clone at `9c139c5`: job 4609's 32 Python modules, pool scripts and seven input files, the base config, the new config and the pool file. BistKA runs stable-baselines3 2.8.0 (the Mac 2.9.2), as for jobs 4528 and 4609; the PPO and A2C defaults the arms state are the same in both.
  - **Tasks:** 280 at 100k timesteps, folds 2016–2022, seeds 42–46: eight arms of `config/pit_hyperparameter_cashcap.yaml` (`tests/test_pit_hyperparameter_config.py`). The locked design itself, retrained here so that every comparison is on one platform, and seven arms that each change one of its training settings: A2C instead of PPO, learning rate 1e-4 or 1e-3 (default 3e-4), entropy coefficient 0.01 (default 0), discount 0.999 (0.99), GAE lambda 0.99 (0.95), and 512 steps per rollout (128). Seeds 42–44 of every arm come first.
    - Checked on the Mac first: a 1,024-step smoke of all eight arms on the 2016 fold trained and evaluated, and each saved model holds its arm's setting and the locked values for the rest.
  - **Estimate:** about 3 hours a task with 32 at once (job 4528's locked-sized arms took 3.0 hours; job 4609's 3.1–3.6 hours at up to 51,051 values, here 25,551). 280 tasks are about nine rounds, so about 24–27 hours, ending around 18:00–21:00 on 2026-12-03. At 40 SHr an hour that is about 950–1,100 SHr.
  - **Finished** at 17:53 on 2026-12-03 (`COMPLETED`, exit 0, 23 h 42 min from 18:11:42; peak memory 32.1 GiB of the 80 GB requested; 729 CPU-hours used of 758 allocated). The smoke stage (8 tasks at 3,000 steps) passed in two minutes; then all 280 tasks finished, none `FAILED`, and `pool_4732.err` is empty. Cost 948 SHr (56,870 billing minutes); 311,036 of 600,000 used, about 4,816 SHr left.
  - **Task times** with 32 at once: 2.8–3.0 hours on average for the PPO arms (longest 3.06 hours) and 0.54 hours for A2C (longest 0.58).
  - **Connection:** the control-master session dropped twice while the job ran (about 12:09 and 15:39 on 2026-12-03, probably when the Mac slept); the user signed in again each time. The job was not affected.
  - **Copied to the Mac** with `rsync`, model files included (2,800 files, 238 MB: 280 curves with their `ppo_model.zip` or `a2c_model.zip`, and the task logs; 13 seconds), into `~/drl_runs/pit_hyperparameter_cashcap_bistka_20261202/`, with `logs/pool_4732.out` and `pool_4732.err` in `~/drl_runs/logs_hp_20261203/`. The SHA-256 of every file matched BistKA's (manifest `logs_hp_20261203/bistka_4732_results.sha256`). Every model replayed its curve on the Mac to within 2.1 × 10⁻⁷. Analysis: [report](../docs/hyperparameter_sensitivity_20261203.md).
- **Job `5004`, reward against equal weight and a fully invested agent (operator-requested, submitted 11:14 on 2026-12-18; "colab or hpc only", then "Signed in to both"):** `sbatch --mem=48G --time=1-00:00:00 --job-name=drl_pool_rel --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261218.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`, on `bistka-compute-01` with 32 CPUs. The SHA-256 of all 196 job files matched commit `a977f70`; replaced files are in `logs/replaced_20261218/`.
  - **Finished** at 21:09 the same day (`COMPLETED`, 9 h 56 min; peak memory 32.9 GiB of 48 GB). The smoke stage passed in two minutes; all 105 tasks finished, none `FAILED`, and the error log is empty. Cost 357 SHr.
  - **Follow-up jobs:** `5005` (ensembles) failed after 4 seconds, because the script did not wait for its own evaluations; fixed in `ffdc6a5`. `5006` depended on it and was cancelled. On 2026-12-22 `5098` (ensembles, 1 min 15 s), `5099` (analysis, 4 min 2 s) and `5100` (controls and leave-one-seed-out, 3 min 10 s) all completed, for about 1 SHr together.
  - **Balance** at 23:29 on 2026-12-22: 332,541 of 600,000 billing minutes used, about 4,458 SHr left; no job queued.
  - **Copied to the Mac** with `rsync`; the SHA-256 of every file matched BistKA's. Results: [report](../docs/relative_reward_20261218.md).
- **Job `5101`, learning from decisions only, with less exploration noise (operator-requested: "Submit the job"; submitted 07:07 on 2026-12-23):** `sbatch --mem=48G --time=1-00:00:00 --job-name=drl_pool_steps --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261222.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`, on `bistka-compute-01` with 32 CPUs. 140 tasks, validation years 2016–2022 only. Plan: [decision steps](../docs/decision_steps_plan_20261222.md).
  - **Code copy:** nine files; their SHA-256 matched commit `0206b89`. The three replaced files are in `logs/replaced_20261223/` and are the versions committed in `f7908f6`, `43f5bc4` and `f2fd4d8`.
  - **Start:** it began within a minute. The smoke stage passed for all four arms by 07:09:47, and 32 tasks were training at 07:09:59 with an empty error log. The saved smoke models carry the intended settings: discount 0.951 per weekly decision and 0.810 per monthly one, and a starting log deviation of −1 only in the low-noise arm.
  - **Follow-up jobs:** `5102` (ensembles, after `5101`) and `5103` (analysis, after `5102`) were queued with `afterok`, so they would run only if the job before them succeeded.
  - **Finished** at 15:07 the same day (`COMPLETED`, 8 h 0 min; peak memory 32.5 GiB of 48 GB): all 140 tasks, none `FAILED`, empty error log. `5102` took 1 min 9 s and `5103` 4 min 56 s; both completed. A 100,000-step model took about 3 hours and a 20,000-step one about 0.6.
  - **Cost:** about 289 SHr for the three jobs. Balance at 21:16 on 2026-12-23: 349,885 of 600,000 billing minutes used, about 4,169 SHr left; no job queued.
  - **Connection:** the control-master session dropped at about 07:41, when the Mac slept; the user signed in again at 21:15. The jobs were not affected.
  - **Copied to the Mac** with `rsync` (1,543 files, 275 MB); the SHA-256 of every file matched BistKA's (`~/drl_runs/logs_steps_20261223/bistka_5101_results.sha256`). Results: [report](../docs/decision_steps_20261223.md).
- **Job `5106`, planted-signal test (operator-requested: "do another experiment"; submitted 22:39 on 2026-12-23):** `sbatch --mem=48G --time=1-00:00:00 --job-name=drl_pool_plant --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261223.tasks slurm/walk_forward_pool.sbatch` in `/lustrefs/project/25sfcs03/drl_thai_stock_20261122`, on `bistka-compute-01` with 32 CPUs. 147 tasks, validation years 2016–2022 only. Plan: [planted signal](../docs/planted_signal_plan_20261223.md).
  - **Code copy:** seven files; their SHA-256 matched commit `36977e1`. The one replaced file, `scripts/run_pit_walk_forward.py`, is in `logs/replaced_20261223b/` and is the version committed in `0206b89`.
  - **Start:** it began within a minute. The smoke stage passed for all seven arms by 22:42 and 32 tasks were training, with an empty error log. Each smoke model reads its own planted input, and the equal-weight curve for 2016 is identical to job `5101`'s, so the extra input leaves the tradable stocks unchanged.
  - **Follow-up jobs:** `5107` (ensembles, after `5106`) and `5108` (analysis, after `5107`), queued with `afterok`.
  - **End:** `5106` `COMPLETED` at 08:07 on 2026-12-24 (9 h 28 min, exit 0, 147 of 147 tasks, no `FAILED`, peak memory 32.0 GiB); `5107` in 55 s (7 evaluations, 0 failed) and `5108` in 11 min 1 s. All three error logs are empty.
  - **Cost:** about 343 SHr for the three jobs. Balance on 2026-12-24: 370,447 of 600,000 billing minutes used, about 3,826 SHr left; no job queued.
  - **Copied to the Mac** with `rsync` (1,775 files, 160 MB); the SHA-256 of every file matched BistKA's (`~/drl_runs/logs_planted_20261224/bistka_5106_results.sha256`). Results: [report](../docs/planted_signal_20261224.md).

## 2026-07-31 Connection And Sync Boundary

- The VPN path reached the BistKA SSH endpoint at `10.205.100.101`.
- The bounded key-only probe was rejected because no accepted public key is configured for `s00658`.
- A password-authenticated refresh was not performed without a separate explicit stored-credential approval.
- Zero jobs were submitted and no remote file was changed.
- The new official SET constituent archive and isolated V3 membership-development capsule remain local and have not been synchronized or deployed.
- The authoritative remote scheduler/quota/release evidence therefore remains the checksum-bound 2026-07-26 snapshot documented in `PROGRESS_CHECKLIST.md`.

## Verified Connection

The project can connect to BistKA with the project user account and password-based SSH.

Verified target:

```text
s00658@10.205.100.101
```

Verified hostname:

```text
bistka-master
```

Project directory:

```text
/lustrefs/project/25sfcs03/drl_thai_stock
```

The BistKA project directory exists, but it is not a git repository. Do not run git commands there expecting normal `pull`, `status`, or branch behavior.

## Sync Method That Worked

Direct `scp` and `rsync` attempts were unreliable during the latest sync. The verified method was:

1. Commit and push local changes to GitHub `main`.
2. SSH into BistKA.
3. Download the GitHub `main` branch archive on the cluster.
4. Extract only the required tracked files into the project directory.

Template command to run from the BistKA project directory:

```bash
curl -L https://github.com/pppppppppppp-North/drl/archive/refs/heads/main.tar.gz \
  -o /tmp/drl_main_latest.tgz

tar -xzf /tmp/drl_main_latest.tgz --strip-components=1 \
  drl-main/README.md \
  drl-main/PROGRESS_CHECKLIST.md \
  drl-main/docs/final_artifacts_manifest.md \
  drl-main/docs/data_sources.md \
  drl-main/docs/external_data_handoff.md \
  drl-main/docs/external_data_provider_request.md \
  drl-main/docs/external_data_intake_checklist.md \
  drl-main/docs/full_external_rebuild.md \
  drl-main/hpc/hpc_sync_status.md \
  drl-main/config/real_ohlcv_full_external.yaml \
  drl-main/data/reference/external_data_manifest_template.csv \
  drl-main/src/data/source_readiness.py \
  drl-main/src/data/intake_validation.py \
  drl-main/tests/test_intake_validation.py \
  drl-main/tests/test_source_readiness.py \
  drl-main/data/reference/set50_or_set100_universe_template.csv \
  drl-main/data/reference/sector_mapping_template.csv \
  drl-main/data/reference/official_macro_long_template.csv \
  drl-main/data/reference/historical_news_sentiment_template.csv \
  drl-main/data/reference/fundamentals_template.csv \
  drl-main/comprehensive_introduction_literature_review.tex \
  drl-main/comprehensive_introduction_literature_review.pdf \
  drl-main/final_project_beamer_100_pages.tex \
  drl-main/final_project_beamer_100_pages.pdf
```

Add or remove paths from the `tar` command as needed. Keep the `drl-main/` prefix because it is the top-level directory inside the GitHub archive.

## Latest Synced Artifacts

The latest sync copied the documentation and readiness artifacts needed to continue from the external-data handoff:

- `docs/external_data_handoff.md`
- `src/data/source_readiness.py`
- `tests/test_source_readiness.py`
- required external data templates in `data/reference/`
- `comprehensive_introduction_literature_review.tex`
- `comprehensive_introduction_literature_review.pdf`
- `README.md`
- `PROGRESS_CHECKLIST.md`
- `docs/final_artifacts_manifest.md`
- `docs/data_sources.md`
- `docs/full_external_rebuild.md`
- `config/real_ohlcv_full_external.yaml`
- `docs/external_data_provider_request.md`
- `docs/external_data_intake_checklist.md`
- `data/reference/external_data_manifest_template.csv`
- `src/data/intake_validation.py`
- `tests/test_intake_validation.py`

## Verification Commands

Run these on BistKA after a sync:

```bash
cd /lustrefs/project/25sfcs03/drl_thai_stock

test -f docs/external_data_handoff.md
test -f comprehensive_introduction_literature_review.pdf

python -m src.data.source_readiness --output reports/source_readiness.csv
python -m src.data.intake_validation \
  --output reports/external_intake_validation.csv \
  --markdown-output reports/external_intake_validation.md
```

The source-readiness and intake-validation commands are expected to exit nonzero until the five required external files are provided. That failure is currently a correct readiness signal, not a code failure.

## Current Boundary

The local project now contains official point-in-time SET50/SET100 membership and sector history for 2021–2024. It is not part of the active BistKA V2 release. The remaining broad-study data blockers are:

- licensed or explicitly authorized OHLCV and corporate actions for the 138-ticker acquisition union,
- licensed trading-status/corporate-action rules that extend the implemented local membership panel into final investability, plus an author-approved locked V3 release,
- point-in-time official macro vintages,
- historical Thai news or sentiment data,
- licensed fundamentals.

Use `docs/external_data_handoff.md` and `docs/data_sources.md` as the source-of-truth handoff for those files.
