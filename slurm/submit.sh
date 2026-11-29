#!/bin/bash
# Submit an experiment list and its evaluation in one go: a short job that
# splits the datasets once, a job array with one task per experiment held on
# it, and an evaluation job held on the array, so everything goes in now and
# the metrics are waiting when you come back. Only light work runs here on the
# login node (checking and listing the experiments): its limit is 1 core, 4 GB.
#
#   slurm/submit.sh                                   # experiments.py, id = timestamp
#   RUN_ID=ch3 slurm/submit.sh                        # a named run, or resume one
#   RUN_ID=ref EXPERIMENTS=path/to/list.py slurm/submit.sh
#   RUN_ID=ch3 DRY_RUN=1 slurm/submit.sh              # print the sbatch commands only
#
# Arguments before `--` go to run_experiments.py, arguments after it go to
# evaluate_results.py:
#
#   RUN_ID=ch3 slurm/submit.sh -- --stride 10
#
# Resources, mail and the rest come from the environment:
#
#   RUN_ID=ch3 CORES=10 TIME=12:00:00 EVAL_CORES=24 EVAL_TIME=12:00:00 \
#   MAIL_USER=you@liverpool.ac.uk slurm/submit.sh
#
# PREP_CORES (default 1) is the cores of the job that splits the data; a core
# comes with about 9 GB, and splitting hepmass needs about 12 GB, so give it 2+.
#
# CORES is what each sampling task requests (-N 1 -n CORES). Match it to the
# experiments' chains: a task runs one chain per core, so chains beyond CORES
# queue inside the task and cores beyond the chain count sit idle.
#
# AFTER=<job id> holds the whole run (its data job, and so everything after it)
# until that job has succeeded, e.g. a pilot's decision job
# (slurm/bigtree_pipeline.sh); AFTER_TYPE=afterany instead waits only for it to
# end, e.g. to resubmit a run's timed-out tasks as soon as its array is over.
# NO_EVAL=1 submits no evaluation job.
#
# DEPEND_TYPE=afterok (the default) runs the evaluation only if every sampling
# task succeeded; afterany runs it regardless, evaluating whatever finished.
# Resubmitting the same RUN_ID reruns only the experiments whose files are
# missing, and evaluates only those without metrics.
#
# Before running this: load your Python and activate the virtualenv (see
# slurm/README.md), and run it from your clone under scratch or fastscratch --
# jobs may not be submitted from home or data, and compute nodes cannot write
# there. Memory is never requested: Barkla allocates it per core.
set -euo pipefail

cd "$(dirname "$0")/.."

# Split the command line at `--`: run_experiments.py args, then evaluate_results.py args.
RUN_ARGS=()
EVAL_ARGS=()
after_separator=0
for arg in "$@"; do
    if [ "$after_separator" -eq 0 ] && [ "$arg" = "--" ]; then
        after_separator=1
        continue
    fi
    if [ "$after_separator" -eq 0 ]; then
        RUN_ARGS+=("$arg")
    else
        EVAL_ARGS+=("$arg")
    fi
done

RUN_ID="${RUN_ID:-$(date +%y%m%d_%H%M)}"
EXPERIMENTS="${EXPERIMENTS:-examples/incremental_decision_tree/experiments.py}"
RESULTS_ROOT="${RESULTS_ROOT:-Results}"
PARTITION="${PARTITION:-nodes}"
CORES="${CORES:-16}"
TIME="${TIME:-12:00:00}"
EVAL_CORES="${EVAL_CORES:-24}"
EVAL_TIME="${EVAL_TIME:-12:00:00}"
DEPEND_TYPE="${DEPEND_TYPE:-afterok}"
MAX_PARALLEL="${MAX_PARALLEL:-}"          # e.g. 8: at most 8 tasks at once
DRY_RUN="${DRY_RUN:-0}"
AFTER="${AFTER:-}"                        # a job id: hold the run until it succeeds
AFTER_TYPE="${AFTER_TYPE:-afterok}"       # or afterany: until it ends
NO_EVAL="${NO_EVAL:-0}"                   # 1: no evaluation job
SPLIT="${SPLIT:-1}"                       # e.g. 4: each experiment as 4 tasks of chains/4
if [ "$SPLIT" -gt 1 ]; then
    # Smaller tasks fit into the gaps on part-used nodes; the evaluation job
    # joins the parts before it evaluates (run_experiments.py --merge-parts).
    RUN_ARGS+=(--split "$SPLIT")
fi

MAIL_OPTS=()
if [ -n "${MAIL_USER:-}" ]; then
    MAIL_OPTS=(--mail-user="$MAIL_USER" --mail-type="${MAIL_TYPE:-BEGIN,END,FAIL}")
fi

if ! python -c "import discretesampling" 2>/dev/null; then
    echo "python cannot import discretesampling: load your Python and activate the" >&2
    echo "virtualenv first, e.g. module load \$DSF_MODULE; source \$DSF_VENV/bin/activate" >&2
    exit 1
fi

RUNNER=examples/incremental_decision_tree/run_experiments.py
WHERE=(--file "$EXPERIMENTS" --run-id "$RUN_ID" --results-root "$RESULTS_ROOT")

# 1. Check the whole list (every entry valid, no two writing the same file)
#    before anything is queued, and size the arrays from it.
N=$(python "$RUNNER" --file "$EXPERIMENTS" --count ${RUN_ARGS[@]+"${RUN_ARGS[@]}"})
python "$RUNNER" --file "$EXPERIMENTS" --list ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} | cut -f1,2 | sed 's/^/  /'

# 2. The jobs read every dataset from the one split the prepare job writes
#    into the run's directory, so none of them re-parses the CSV.
case "$RESULTS_ROOT" in
    /*) export DSF_DATA_CACHE="$RESULTS_ROOT/$RUN_ID/data" ;;
    *)  export DSF_DATA_CACHE="$PWD/$RESULTS_ROOT/$RUN_ID/data" ;;
esac

# Each command is its sbatch options, then the script and its arguments; the
# dependency on the job before goes in between, once that job's id is known.
PREP_DEP=()
if [ -n "$AFTER" ]; then PREP_DEP=(--dependency="$AFTER_TYPE:$AFTER"); fi
PREP_OPTS=(sbatch --parsable --job-name="dsf_prep_$RUN_ID" ${PREP_DEP[@]+"${PREP_DEP[@]}"}
           --partition="$PARTITION" --nodes=1 --ntasks="${PREP_CORES:-1}" --time="${PREP_TIME:-0:30:00}"
           ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"})
PREP_SCRIPT=(slurm/prepare.sbatch "${WHERE[@]}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"})
array="0-$((N - 1))"
if [ -n "$MAX_PARALLEL" ]; then array+="%$MAX_PARALLEL"; fi
SAMPLE_OPTS=(sbatch --parsable --array="$array" --job-name="dsf_$RUN_ID"
             --partition="$PARTITION" --nodes=1 --ntasks="$CORES" --time="$TIME"
             ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"})
SAMPLE_SCRIPT=(slurm/experiment.sbatch "${WHERE[@]}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"})
EVAL_OPTS=(sbatch --parsable --job-name="dsf_eval_$RUN_ID"
           --partition="$PARTITION" --nodes=1 --ntasks="$EVAL_CORES" --time="$EVAL_TIME"
           ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"})
EVAL_SCRIPT=(slurm/evaluate.sbatch --run-id "$RUN_ID" --results-root "$RESULTS_ROOT"
             ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"})

if [ "$DRY_RUN" = 1 ]; then
    echo "DSF_DATA_CACHE=$DSF_DATA_CACHE"
    echo "${PREP_OPTS[*]} ${PREP_SCRIPT[*]}"
    echo "${SAMPLE_OPTS[*]} --dependency=afterok:<prepare job> ${SAMPLE_SCRIPT[*]}"
    if [ "$NO_EVAL" != 1 ]; then
        echo "${EVAL_OPTS[*]} --dependency=$DEPEND_TYPE:<sampling job> ${EVAL_SCRIPT[*]}"
    fi
    exit 0
fi

mkdir -p logs

# 3. The data, split once.
PREP_JOB=$("${PREP_OPTS[@]}" "${PREP_SCRIPT[@]}")
PREP_JOB="${PREP_JOB%%;*}"             # --parsable may append ";cluster"

# 4. Sampling: one task per experiment, held until the data is there.
RUN_JOB=$("${SAMPLE_OPTS[@]}" --dependency="afterok:$PREP_JOB" "${SAMPLE_SCRIPT[@]}")
RUN_JOB="${RUN_JOB%%;*}"

# 5. Evaluation, held on the sampling array.
EVAL_JOB="none"
if [ "$NO_EVAL" != 1 ]; then
    EVAL_JOB=$("${EVAL_OPTS[@]}" --dependency="$DEPEND_TYPE:$RUN_JOB" "${EVAL_SCRIPT[@]}")
    EVAL_JOB="${EVAL_JOB%%;*}"
fi

echo
echo ">>> run id    $RUN_ID  ->  $RESULTS_ROOT/$RUN_ID"
echo ">>> data      job $PREP_JOB${AFTER:+   (held on $AFTER_TYPE:$AFTER)}"
echo ">>> sampling  job $RUN_JOB   ($N tasks, $CORES cores each, $TIME), held on afterok:$PREP_JOB"
echo ">>> metrics   job $EVAL_JOB   ($EVAL_CORES cores, $EVAL_TIME), held on $DEPEND_TYPE:$RUN_JOB"
echo ">>> logs in logs/, watch with: squeue -u \$USER"
