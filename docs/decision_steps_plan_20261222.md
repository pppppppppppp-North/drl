# Plan: Learning From Decisions Only, With Less Exploration Noise (RQ1)

Date: 2026-12-22
Status: **done on 2026-12-23** ([results](decision_steps_20261223.md)); submitted that day on the operator's explicit go-ahead (BistKA jobs `5101`, `5102` and `5103`). The arms and the reading rule below were fixed in commit `17eb06e`, before the job was submitted, and have not changed.
Files: `config/pit_decision_steps_full.yaml`, `slurm/pools/bistka_20261222.tasks`, `slurm/pools/ensembles_20261222.txt`, `slurm/pit_decision_steps_analysis.sbatch`, `config/decision_steps_candidates_20261222.yaml`.

## Why

The [fully invested agent](relative_reward_20261218.md) is level with equal weight, but it still learns little about which stocks to hold. Two features of its training add noise:

- **Four of every five training samples are actions that did nothing.** The environment steps one session at a time but uses the action only every fifth session. PPO still learns from every sampled action. The inputs do not say which sessions are decisions, so the agent cannot tell them apart.
- **The random exploration is large.** Sampled scores have a standard deviation of 1, and it is still about 0.95 after 100,000 steps. In a simulation with 43 stocks, that noise alone turns over about 100% of the portfolio a week, which costs about 0.20% a week during training. At a deviation of 0.37 it is about 41% and 0.08%.

Neither affects how a trained agent is evaluated, because evaluation uses the agent's mean action. Both may hide the small differences between stocks that the agent should learn.

## The change

With `training.decision_steps: true`, one training step covers one decision: the action is applied, the portfolio is held to the next decision, and the reward is the discounted sum of the sessions in between. The discount between decisions is 0.99 to the power of the sessions between them, so the objective stays the same. Validation is unchanged. Code: `src/envs/decision_period_env.py`, with tests in `tests/test_decision_period_env.py`.

## The arms

All are fully invested and equal `pit_cashcap_full` except for what the table shows (`tests/test_pit_decision_steps_config.py`). Seeds 42–46, validation years 2016–2022.

| Arm | Training steps | Decisions every | Starting deviation | Question |
| --- | ---: | ---: | ---: | --- |
| Reference: `pit_cashcap_full` (job 5004) | 100,000 sessions (20,000 decisions) | 5 sessions | 1 | |
| `pit_full_steps_20k` | 20,000 decisions | 5 sessions | 1 | Is a fifth of the training as good without the idle samples? |
| `pit_full_steps` | 100,000 decisions | 5 sessions | 1 | Do five times as many decisions help? |
| `pit_full_steps_lownoise` | 100,000 decisions | 5 sessions | 0.37 | Does less exploration noise help? |
| `pit_full_steps_monthly_20k` | 20,000 decisions | 21 sessions | 1 | Does deciding monthly, as the benchmark does, help? |

## How the results will be read

- **Main comparison:** each arm's five-seed ensemble with the 0.5-point band against the reference's ensemble, by Sharpe difference with the project's bootstrap. The training change counts as an improvement only if the difference holds after a Holm correction for the four arms.
- **Against equal weight:** an arm counts as ahead only if it beats both monthly equal weight and equal weight on its own schedule and band. The monthly arm's control is new: `pit_equal_weight_monthly_band`.
- **Size needed:** the last ensemble's interval against equal weight was about ±0.03 wide in Sharpe ratio. A lead below about 0.45 points a year will therefore not be significant; the fully invested ensemble's lead was 0.28.
- **Robustness:** if an arm is ahead, it is rebuilt with each seed left out before anything is claimed.
- **Designs counted:** these are designs 52–55 in the deflated Sharpe ratio.
- **What it cannot show:** the test years and the holdout are spent. A good result here is a lead to report as exploratory, not a new selected design, and the locked results stay as they are.

## Cost

- **Work:** 140 models. 70 of them have 100,000 steps and 70 have 20,000.
- **Time:** about 8–10 hours on 32 CPUs. Job 5004 took 2.6–3.0 hours for each 100,000-step model. The extra sessions add little: one environment step takes about 0.08 ms on the Mac, against about 100 ms for a full training step on BistKA.
- **Service hours:** about 300–360 SHr of the 4,458 left.

## Commands

After the go-ahead: copy the job's files to BistKA, check their SHA-256 against the commit, and then run this in the project folder:

```bash
P=$(sbatch --parsable --mem=48G --time=1-00:00:00 --job-name=drl_pool_steps --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261222.tasks slurm/walk_forward_pool.sbatch)
E=$(sbatch --parsable --dependency=afterok:$P --export=ALL,PROJECT_DIR=$PWD,ENSEMBLES=slurm/pools/ensembles_20261222.txt slurm/pit_ensemble_eval.sbatch)
sbatch --dependency=afterok:$E --export=ALL,PROJECT_DIR=$PWD slurm/pit_decision_steps_analysis.sbatch
```

The pool's smoke stage trains each arm for 3,000 steps first and stops the job if one fails.
