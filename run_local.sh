#!/bin/bash
# ---------------------------------------------------------------------------
# Launcher WITHOUT SLURM: runs lines of runs.tsv in parallel on the current
# machine (use inside tmux or nohup).
#
#   bash run_local.sh FIRST LAST N_PARALLEL
#
# Examples:
#   bash run_local.sh 1 1 1        # only the exact validation run
#   bash run_local.sh 2 291 16     # everything else, 16 at a time
#
# Finished runs are skipped and interrupted runs resume from their last
# epoch, so the same command can be launched again safely.
# One log per run in logs/task_N.log.
# ---------------------------------------------------------------------------
set -euo pipefail

FIRST=${1:?Give the first line}
LAST=${2:?Give the last line}
NPAR=${3:-4}

# ---- PATHS (adjust if needed) ----
DIR=$(cd "$(dirname "$0")" && pwd)
NETCDF=${NETCDF:-$DIR/../chirps_normalized.nc}
REFERENCE=${REFERENCE:-$DIR/../reference/BMUs.npy}
OUT=${OUT:-$DIR/../runs_revision}
PLAN=${PLAN:-runs.tsv}                          # another plan: PLAN=runs_extra.tsv
DATA=${DATA:-$DIR/..}                           # replaces DATA/ in the plan
LOGS=$DIR/logs; [ "$PLAN" != "runs.tsv" ] && LOGS=$DIR/logs_$(basename "$PLAN" .tsv)
PYTHON=${PYTHON:-python}
# ---------------------------------------

for f in "$NETCDF" "$REFERENCE"; do
  [ -f "$f" ] || { echo "Not found: $f"; exit 1; }
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOGS" "$OUT"
export DIR NETCDF REFERENCE OUT PYTHON PLAN DATA LOGS

echo "Running lines $FIRST to $LAST of $PLAN, $NPAR at a time. Logs in $LOGS/"
seq "$FIRST" "$LAST" | xargs -P "$NPAR" -I{} bash -c '
  LINE=$(awk -F"\t" -v id={} "\$1==id" "$DIR/$PLAN")
  [ -z "$LINE" ] && { echo "  MISSING {}  no such line in $PLAN"; exit 0; }
  ARGS=$(echo "$LINE" | cut -f4 | sed "s#REFERENCE#$REFERENCE#; s#DATA/#$DATA/#g")
  case "$ARGS" in *--netcdf*) DATAARG="" ;; *) DATAARG="--netcdf $NETCDF" ;; esac
  {
    echo "task {} | $(echo "$LINE" | cut -f2,3)"
    $PYTHON -u "$DIR/som_epoch_runs.py" $DATAARG --out "$OUT" --resume $ARGS
  } > "$LOGS/task_{}.log" 2>&1 \
    && echo "  ok    {}  $(echo "$LINE" | cut -f3)" \
    || echo "  ERROR {}  see $LOGS/task_{}.log"
'
echo "Done."
