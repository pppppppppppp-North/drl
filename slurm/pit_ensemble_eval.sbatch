#!/bin/bash
#SBATCH --job-name=drl_ens
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --partition=compute-long
#SBATCH --account=25sfcs03
#SBATCH --output=logs/ens_%j.out
#SBATCH --error=logs/ens_%j.err

# Seed-ensemble evaluation with the no-trade band (scripts/evaluate_pit_seed_ensemble.py, no training) for the
# walk-forward runs listed in ENSEMBLES, on the machine that trained them, so each model's replay matches its
# saved validation curve exactly. Validation years only. Each line of the list:
#
#   <config> <source run> <variant> <output dir>
#
# Submit after a pool job:
#   sbatch --dependency=afterok:<pool job> --export=ALL,PROJECT_DIR=$PWD,ENSEMBLES=slurm/pools/ensembles_20261218.txt slurm/pit_ensemble_eval.sbatch
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-/lustrefs/project/25sfcs03/drl_thai_stock}"
ENV_DIR="${ENV_DIR:-/lustrefs/project/25sfcs03/envs/drl_env}"
PYTHON="${PYTHON:-$ENV_DIR/bin/python}"
ENSEMBLES="${ENSEMBLES:?set ENSEMBLES to a list file}"
BAND="${BAND:-0.005}"

cd "$PROJECT_DIR"
test -x "$PYTHON"
test -f "$ENSEMBLES"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/pycache_${USER:-drl}_${SLURM_JOB_ID:-local}"
echo "host $(hostname) start $(date -Is) list $ENSEMBLES"
"$PYTHON" --version
# The loop reads from a process substitution, not a pipe: in a pipe it would run in a subshell and "wait" would not
# see its background evaluations (job 5005 ended after 4 seconds that way).
pids=()
while read -r config source variant out; do
  echo "$(date -Is) $variant from $source -> $out"
  "$PYTHON" -m scripts.evaluate_pit_seed_ensemble --config "$config" --source-run "$source" --variant "$variant" \
    --output-dir "$out" --band "$BAND" --modes ensemble_band > "$out.log" 2>&1 &
  pids+=($!)
done < <(grep -vE '^[[:space:]]*(#|$)' "$ENSEMBLES")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "$(date -Is) ${#pids[@]} evaluations ended, $failed failed"
for out in $(grep -vE '^[[:space:]]*(#|$)' "$ENSEMBLES" | awk '{print $4}'); do
  test -f "$out/ensemble_receipt.json" || { echo "missing $out/ensemble_receipt.json (see $out.log)"; exit 1; }
done
echo "end $(date -Is)"
