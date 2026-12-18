#!/bin/bash
#SBATCH --job-name=drl_ana_rel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --partition=compute-long
#SBATCH --account=25sfcs03
#SBATCH --output=logs/ana_%j.out
#SBATCH --error=logs/ana_%j.err

# Analysis of BistKA job 5004 (config/pit_relative_reward_cashcap.yaml) after its ensembles (job 5005), on BistKA
# because the user asked for nothing to run on the Mac. No training: diagnostics of every arm and of the reference
# (pit_cashcap_hp_locked of job 4732), the summary tables with the bootstrap Sharpe tests against equal weight and
# the reference, and the decision-7 scores. Validation years 2016-2022 only. Submit with
#   sbatch --dependency=afterok:<ensemble job> --export=ALL,PROJECT_DIR=$PWD slurm/pit_relative_reward_analysis.sbatch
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
S=$R/pit_relative_reward_cashcap_bistka_20261218
H=$R/pit_hyperparameter_cashcap_bistka_20261202
O=$R/pit_walk_forward_combined_relative_reward_20261218
mkdir -p "$O"
# variant, ensemble folder, short name
ARMS="pit_cashcap_rel_ew:$R/pit_rel_ew_ensemble_20261218:rel_ew
pit_cashcap_full:$R/pit_full_ensemble_20261218:full
pit_cashcap_rel_ew_full:$R/pit_rel_ew_full_ensemble_20261218:rel_ew_full
pit_cashcap_hp_locked:$R/pit_hp_locked_ensemble_bistka_20261218:locked"
ENS=""
for line in $ARMS; do
  IFS=: read -r v e a <<< "$line"
  ENS="$ENS $e"
  src=$S; [[ "$a" == locked ]] && src=$H
  "$PYTHON" -m scripts.walk_forward_agent_diagnostics --run-dir "$e" --variant "${v}_ensemble_band" \
    --prefix diagnostics_ensemble_band
  "$PYTHON" -m scripts.walk_forward_agent_diagnostics --run-dir "$src" --variant "$v" --output-dir "$O" \
    --prefix "diagnostics_single_$a"
done
"$PYTHON" -m scripts.aggregate_walk_forward_reward --run-dir "$S" --extra-run-dirs $ENS "$H" \
  --variants pit_cashcap_rel_ew pit_cashcap_full pit_cashcap_rel_ew_full pit_cashcap_hp_locked \
  --seeds 42 43 44 45 46 --n-trials 51 --output-dir "$O" \
  --references pit_equal_weight_monthly pit_cashcap_hp_locked pit_cashcap_hp_locked_ensemble_band
"$PYTHON" -m scripts.aggregate_walk_forward_reward --run-dir "$S" --extra-run-dirs $ENS --variants \
  --n-trials 51 --output-dir "$O/ensembles_only" \
  --references pit_equal_weight_monthly pit_cashcap_hp_locked_ensemble_band
"$PYTHON" -m scripts.rank_final_candidates --candidates config/relative_reward_candidates_20261218.yaml \
  --base "$R" --output-dir "$O/decision7"
echo "end $(date -Is)"
