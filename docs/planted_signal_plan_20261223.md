# Plan: Can the Agent Find a Signal When There Is One? (RQ1)

Date: 2026-12-23
Status: **done; see the [report](planted_signal_20261224.md).** Submitted on 2026-12-23 on the operator's request (BistKA jobs `5106`, `5107` and `5108`). The arms and the reading rule below were fixed in commit `36977e1`, before the job was submitted.
Files: `config/pit_planted_signal.yaml`, `src/features/planted_signal.py`, `scripts/planted_signal_checks.py`, `slurm/pools/bistka_20261223.tasks`, `slurm/pools/ensembles_20261223.txt`, `slurm/pit_planted_signal_analysis.sbatch`.

## Why

The learned designs end up close to equal weight, and [cleaner training](decision_steps_20261223.md) did not change that. There are two explanations, and they call for different next steps:

- **The inputs hold too little.** Then no training change will help.
- **The agent cannot learn a signal of realistic strength.** Then the 55 designs tried so far say little about the data, and the method is what needs to change.

A signal of known strength separates the two. The same agent gets one extra stock input that really does predict returns, by a chosen amount, and the test is whether it uses it.

## The planted signal

> **It contains future returns by construction.** No return of these arms is an achievable performance. They are not designs, are not compared with the designs' results and are not candidates for selection.

- **What it predicts:** each stock's return over the 21 sessions after the trade, ranked against the other stocks.
- **Strength:** the correlation between the signal and that ranking. On the real prices, a strength of 0.05 gives a mean rank correlation of 0.048 with the returns of the SET50 members in 2016–2022; 0.10 gives 0.088, 0.20 gives 0.170 and 0.40 gives 0.339.
- **What is realistic:** the project's [LSTM forecaster](pit_lstm_forecast_5seeds_20261202.md) reaches about 0.04 from the real inputs. So 0.05 stands for a realistic signal, 0.10 for a very good one, and 0.20 and 0.40 for signals no one should expect.
- **Noise:** the rest of the signal is noise that changes as slowly as the future returns do. All strengths share the same noise.
- **No test-year data:** every session after 2022-12-30 is dropped before any future return is computed (tested).

## The arms

Everything not shown equals the fully invested design (`tests/test_pit_planted_signal_config.py`). Seeds 42–44, validation years 2016–2022, 0.20% cost per side.

| Arm | Signal | Decides every | Training | Question |
| --- | ---: | ---: | --- | --- |
| `planted_000` | 0 (noise) | 21 sessions | 80,000 decisions | What does an agent do with a useless input? |
| `planted_005` | 0.05 | 21 sessions | 80,000 decisions | Can it use a realistic signal? |
| `planted_010` | 0.10 | 21 sessions | 80,000 decisions | A very good one? |
| `planted_020` | 0.20 | 21 sessions | 80,000 decisions | A strong one? |
| `planted_040_20k` | 0.40 | 21 sessions | 20,000 decisions | An obvious one, with short training? |
| `planted_020_daily` | 0.20 | 5 sessions | 100,000 daily steps | Could the training used until 2026-12-22 find a strong one? |
| `planted_020_weekly_20k` | 0.20 | 5 sessions | 20,000 decisions | The same decisions without the idle samples? |

**Why monthly decisions:** weekly trading costs more than a realistic signal earns. In a quick calculation on 2016–2022 prices, trading the 0.05 signal directly made about 3.8% a year with weekly trades and 8.2% with monthly ones, against 5.6% for equal weight. So a weekly agent would be right to ignore it, and the test would show nothing.

## How the results will be read

- **Main measure, signal tilt:** how much more of the signal a portfolio holds than an even split of the same stocks: the weighted mean of the signal minus its plain mean, averaged over the decisions. It is 0 for an agent that ignores the signal and about 1 for a rule that trades it directly. It is used instead of returns because at 0.05 even that rule's lead over equal weight is too noisy to be significant in seven years.
- **An arm uses its signal** if all three hold for the single models, averaged over the seeds:
  1. the tilt is above zero in all seven validation years;
  2. its average is above the largest yearly tilt, in size, of the noise arm;
  3. it is at least 10% of the direct rule's tilt.
- **Changed before any run:** the first version used the rank correlation between weights and signal. A trial with made-up agents showed that it ignores size: an agent with a negligible tilt scored 0.40. It is still reported.
- **Returns, second measure:** each arm's three-seed ensemble with the 0.5-point band against monthly equal weight, by Sharpe difference with the project's bootstrap and a Holm correction for the six arms with a signal. The share of the yardstick rule's lead that the agent captures is reported next to it.
- **Yardstick:** weights proportional to `exp(signal)`, on the same schedule, with the same band and costs. The agent can represent this rule exactly.

| Weakest signal that is used | What it means | Next step |
| --- | --- | --- |
| 0.05 | The agent can learn signals as weak as a real forecaster's. Its near-equal weights then point to the inputs. | Stop changing the agent; better data or a longer history. |
| 0.10 or 0.20 | The agent needs more than the real inputs can be expected to give. The method is a limit. | Help it learn: for example give it a supervised forecast as an input. |
| None | This training cannot learn to pick stocks, even from a strong signal. | The earlier designs do not test the data. Change the learning method first. |

- **Daily against decision steps:** `planted_020_daily` and `planted_020_weekly_20k` make the same number of decisions. Their tilts show whether the idle samples hide a signal that is really there.
- **What it cannot show:** the planted signal is one clean input. A real signal may have to be put together from several inputs, which is harder. So "used at 0.05" would not prove that the agent finds every real signal of that size.
- **Designs counted:** none. The count in the deflated Sharpe ratio stays 55.

## Cost

- **Work:** 147 models: 21 of 100,000 steps, 84 of 80,000 and 42 of 20,000.
- **Time:** about 9.5–10 hours on 32 CPUs, at the 3 hours per 100,000 steps of job 5101.
- **Service hours:** about 350 SHr of the 4,169 left.

## Commands

On BistKA, from the project folder:

```bash
P=$(sbatch --parsable --mem=48G --time=1-00:00:00 --job-name=drl_pool_plant --export=ALL,PROJECT_DIR=$PWD,POOL=slurm/pools/bistka_20261223.tasks slurm/walk_forward_pool.sbatch)
E=$(sbatch --parsable --cpus-per-task=8 --dependency=afterok:$P --export=ALL,PROJECT_DIR=$PWD,ENSEMBLES=slurm/pools/ensembles_20261223.txt slurm/pit_ensemble_eval.sbatch)
sbatch --dependency=afterok:$E --export=ALL,PROJECT_DIR=$PWD slurm/pit_planted_signal_analysis.sbatch
```

The pool's smoke stage trains each arm for 3,000 steps first and stops the job if one fails.
