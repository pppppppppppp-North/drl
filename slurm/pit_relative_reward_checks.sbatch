#!/bin/bash
#SBATCH --job-name=drl_chk_rel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --partition=compute-long
#SBATCH --account=25sfcs03
#SBATCH --output=logs/chk_%j.out
#SBATCH --error=logs/chk_%j.err

# Two checks on the 2026-12-18 arms after the analysis job (no training; validation years 2016-2022 only):
# 1. the schedule controls (scripts/pit_schedule_controls.py): equal weight on the agent's weekly schedule, with and
#    without the ensembles' 0.5-point band, and the Sharpe tests of every ensemble against them;
# 2. the two fully invested ensembles rebuilt without each seed in turn, since the A2C ensemble's lead of
#    2026-12-03 rested on one seed.
# Submit with: sbatch --export=ALL,PROJECT_DIR=$PWD slurm/pit_relative_reward_checks.sbatch
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-/lustrefs/project/25sfcs03/drl_thai_stock}"
ENV_DIR="${ENV_DIR:-/lustrefs/project/25sfcs03/envs/drl_env}"
PYTHON="${PYTHON:-$ENV_DIR/bin/python}"
cd "$PROJECT_DIR"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/pycache_${USER:-drl}_${SLURM_JOB_ID:-local}"
echo "host $(hostname) start $(date -Is)"

R=results
CFG=config/pit_relative_reward_cashcap.yaml
S=$R/pit_relative_reward_cashcap_bistka_20261218
C=$R/pit_schedule_controls_20261222
L=$R/pit_relative_reward_leave_one_seed_20261222
O=$R/pit_walk_forward_combined_relative_reward_checks_20261222
mkdir -p "$C" "$L" "$O"

pids=()
wait_all() { local bad=0 p; for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done; pids=(); [[ $bad == 0 ]] || { echo "$bad step(s) failed"; exit 1; }; }

"$PYTHON" -m scripts.pit_schedule_controls --config $CFG --run-dir "$C" --years 2016 2017 2018 2019 2020 2021 2022 \
  > "$C/controls.log" 2>&1 & pids+=($!)
for v in pit_cashcap_full pit_cashcap_rel_ew_full; do
  for drop in 42 43 44 45 46; do
    seeds=(); for s in 42 43 44 45 46; do [[ $s == "$drop" ]] || seeds+=("$s"); done
    "$PYTHON" -m scripts.evaluate_pit_seed_ensemble --config $CFG --source-run "$S" --variant $v --seeds "${seeds[@]}" \
      --output-dir "$L/${v}_without_$drop" --band 0.005 --modes ensemble_band > "$L/${v}_without_$drop.log" 2>&1 & pids+=($!)
    [[ ${#pids[@]} -lt 8 ]] || wait_all
  done
done
wait_all
echo "controls and ensembles done $(date -Is)"; cat "$C/controls.log"

ENS="$R/pit_rel_ew_ensemble_20261218 $R/pit_full_ensemble_20261218 $R/pit_rel_ew_full_ensemble_20261218 $R/pit_hp_locked_ensemble_bistka_20261218"
"$PYTHON" -m scripts.aggregate_walk_forward_reward --run-dir "$C" --extra-run-dirs $ENS --variants --n-trials 51 \
  --output-dir "$O" --references pit_equal_weight_monthly pit_equal_weight_weekly_band pit_equal_weight_weekly
echo "end $(date -Is)"
