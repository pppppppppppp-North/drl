#!/bin/bash
#SBATCH --job-name=drl_ana_steps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --partition=compute-long
#SBATCH --account=25sfcs03
#SBATCH --output=logs/ana_%j.out
#SBATCH --error=logs/ana_%j.err

# Analysis of the decision-step arms (config/pit_decision_steps_full.yaml) after their training and ensemble jobs.
# No training: diagnostics of every arm, the summary tables with the bootstrap Sharpe tests against equal weight, the
# schedule controls (equal weight on the agent's schedule) and the fully invested arm trained on daily steps, and the
# decision-7 scores. 55 designs are counted: 51 up to job 5004 and these four. Validation years 2016-2022 only.
#   sbatch --dependency=afterok:<ensemble job> --export=ALL,PROJECT_DIR=$PWD slurm/pit_decision_steps_analysis.sbatch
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
S=$R/pit_decision_steps_full_bistka_20261222
F=$R/pit_relative_reward_cashcap_bistka_20261218
C=$R/pit_schedule_controls_steps_20261222
O=$R/pit_walk_forward_combined_decision_steps_20261222
mkdir -p "$O" "$C"
ARMS=(pit_full_steps_20k pit_full_steps pit_full_steps_lownoise pit_full_steps_monthly_20k)
ENS=("$R/pit_full_ensemble_20261218")
# The controls come first, because the tests below read them (about 1.5 minutes).
"$PYTHON" -m scripts.pit_schedule_controls --config config/pit_decision_steps_full.yaml --run-dir "$C" \
  --years 2016 2017 2018 2019 2020 2021 2022 > "$O/controls.log" 2>&1
pids=()
for v in "${ARMS[@]}"; do
  e=$R/${v}_ensemble_20261222; ENS+=("$e")
  every=5; [[ "$v" == *monthly* ]] && every=21
  (
    "$PYTHON" -m scripts.walk_forward_agent_diagnostics --run-dir "$e" --variant "${v}_ensemble_band" \
      --rebalance-every $every --prefix diagnostics_ensemble_band
    "$PYTHON" -m scripts.walk_forward_agent_diagnostics --run-dir "$S" --variant "$v" --rebalance-every $every \
      --output-dir "$O" --prefix "diagnostics_single_$v"
  ) > "$O/diagnostics_$v.log" 2>&1 & pids+=($!)
done
"$PYTHON" -m scripts.aggregate_walk_forward_reward --run-dir "$S" --extra-run-dirs "$F" "$C" "${ENS[@]}" \
  --variants "${ARMS[@]}" pit_cashcap_full --seeds 42 43 44 45 46 --n-trials 55 --output-dir "$O" \
  --references pit_equal_weight_monthly pit_equal_weight_weekly_band pit_equal_weight_monthly_band pit_cashcap_full \
  pit_cashcap_full_ensemble_band > "$O/aggregate.log" 2>&1 & pids+=($!)
"$PYTHON" -m scripts.rank_final_candidates --candidates config/decision_steps_candidates_20261222.yaml \
  --base "$R" --output-dir "$O/decision7" > "$O/decision7.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
tail -n 40 "$O/aggregate.log" "$O/decision7.log"
[[ $bad == 0 ]] || { echo "$bad step(s) failed (see $O/*.log)"; exit 1; }
echo "end $(date -Is)"
