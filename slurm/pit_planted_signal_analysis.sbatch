#!/bin/bash
#SBATCH --job-name=drl_ana_plant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --partition=compute-long
#SBATCH --account=25sfcs03
#SBATCH --output=logs/ana_%j.out
#SBATCH --error=logs/ana_%j.err

# Analysis of the planted-signal arms (config/pit_planted_signal.yaml) after their training and ensemble jobs. No
# training: the yardstick rules and the signal use of every arm, the summary tables with the bootstrap Sharpe tests, and
# the diagnostics. The arms are a test of the method, not candidates, so no decision-7 score is computed and the number
# of designs tried stays 55. Validation years 2016-2022 only.
#   sbatch --dependency=afterok:<ensemble job> --export=ALL,PROJECT_DIR=$PWD slurm/pit_planted_signal_analysis.sbatch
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
S=$R/pit_planted_signal_bistka_20261223
C=$R/pit_schedule_controls_steps_20261222
Y=$R/pit_planted_rules_20261223
O=$R/pit_walk_forward_combined_planted_signal_20261223
mkdir -p "$O" "$Y"
ARMS=(planted_000 planted_005 planted_010 planted_020 planted_040_20k planted_020_daily planted_020_weekly_20k)
ENS=(); for v in "${ARMS[@]}"; do ENS+=("$R/pit_${v}_ensemble_20261223"); done
# The yardstick rules come first, because the tests below read them.
"$PYTHON" -m scripts.planted_signal_checks --config config/pit_planted_signal.yaml --source-run "$S" \
  --ensembles "${ENS[@]}" --rules-dir "$Y" --output-dir "$O" > "$O/signal_use.log" 2>&1
pids=()
for v in "${ARMS[@]}"; do
  every=21; [[ "$v" == planted_020_daily || "$v" == planted_020_weekly_20k ]] && every=5
  (
    "$PYTHON" -m scripts.walk_forward_agent_diagnostics --run-dir "$R/pit_${v}_ensemble_20261223" \
      --variant "${v}_ensemble_band" --rebalance-every $every --prefix diagnostics_ensemble_band
    "$PYTHON" -m scripts.walk_forward_agent_diagnostics --run-dir "$S" --variant "$v" --rebalance-every $every \
      --output-dir "$O" --prefix "diagnostics_single_$v"
  ) > "$O/diagnostics_$v.log" 2>&1 & pids+=($!)
done
"$PYTHON" -m scripts.aggregate_walk_forward_reward --run-dir "$S" --extra-run-dirs "$C" "$Y" "${ENS[@]}" \
  --variants "${ARMS[@]}" --seeds 42 43 44 --n-trials 55 --output-dir "$O" \
  --references pit_equal_weight_monthly pit_equal_weight_weekly_band pit_equal_weight_monthly_band planted_000 \
  planted_000_ensemble_band planted_020_daily planted_020_daily_ensemble_band > "$O/aggregate.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
tail -n 40 "$O/signal_use.log" "$O/aggregate.log"
[[ $bad == 0 ]] || { echo "$bad step(s) failed (see $O/*.log)"; exit 1; }
echo "end $(date -Is)"
