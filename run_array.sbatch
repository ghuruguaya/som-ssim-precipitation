#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM job array: one SOM run per line of runs.tsv.
#
#   python make_run_plan.py                 # writes runs.tsv
#   N=$(wc -l < runs.tsv)
#   sbatch --array=1-${N}%20 run_array.sbatch
#
# Only one group, e.g. the validation run (line 1) first:
#   sbatch --array=1 run_array.sbatch
#
# A run that hits the time limit is resumed from its last epoch by
# re-submitting the same task id (finished runs are skipped).
# ADJUST: partition, time, Python environment and paths.
# ---------------------------------------------------------------------------
#SBATCH --job-name=som_rev
#SBATCH --partition=CHANGE_ME
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --output=logs/som_%A_%a.out

set -euo pipefail

NETCDF=${NETCDF:-$HOME/som/chirps_normalized.nc}          # same file as the reference run
REFERENCE=${REFERENCE:-$HOME/som/reference/BMUs.npy}          # BMUs.npy of the reference 4x4 run
OUT=${OUT:-$HOME/som/runs_revision}
SCRIPT=${SCRIPT:-$HOME/som/som_epoch_runs.py}

# source ~/som-env/bin/activate   # ADJUST: your Python environment

# scipy.ndimage and numpy here are single-threaded per run; keep it that way so
# that many array tasks share the node without oversubscribing it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs "$OUT"
LINE=$(awk -F'\t' -v id="$SLURM_ARRAY_TASK_ID" '$1==id' runs.tsv)
[ -z "$LINE" ] && { echo "No line $SLURM_ARRAY_TASK_ID in runs.tsv"; exit 1; }
ARGS=$(echo "$LINE" | cut -f4 | sed "s#REFERENCE#$REFERENCE#")
echo "task $SLURM_ARRAY_TASK_ID | $(echo "$LINE" | cut -f2,3)"
echo "args: $ARGS"

python -u "$SCRIPT" --netcdf "$NETCDF" --out "$OUT" --resume $ARGS
