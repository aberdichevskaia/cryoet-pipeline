#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.log
#
# An MRA classification computed by the pipeline's port on the MDC cluster (max),
# on four A40s, with its classification report. A new run is one command from the
# repo root, with the variables scripts/dynamo_mra_mdc.sbatch takes for Dynamo:
#
#   EXPORT=outputs/ryr1/dynamo/bin8-2x-pad NAME=mra_pad_ssn_g2atan3 \
#       SEEDS="subset subset noise" SCHEDULE=coarse_to_fine FIRST_LOWPASS=53.76 \
#       LAST_LOWPASS=29.4 DIAMETER=340 GLOBAL_ROUNDS=2 \
#       sbatch --export=ALL --job-name=mra_pad_ssn_g2atan3 scripts/mra_port_run.sbatch
#
# (g2atan's own variables, which Dynamo ran on 32 cores as mra_pad_ssn_g2atan.)
# Or, with no export at all, from the particle stacks of a pipeline project's
# registry, read where they are (docs/mra_from_registry.md): SOURCE, the project;
# LANE, the stacks' label (the lane's variant); SERIES, the tilt-series in the order
# to number them; DECOY_LANE for decoy stacks after them; the run is
# $SOURCE/mra/$NAME:
#
#   SOURCE=outputs/ryr1 LANE=bin8 SERIES="039 096 097 125 161" NAME=mra_ssn \
#       SEEDS="subset subset noise" SCHEDULE=coarse_to_fine FIRST_LOWPASS=53.76 \
#       LAST_LOWPASS=29.4 DIAMETER=340 \
#       sbatch --export=ALL --job-name=mra_ssn scripts/mra_port_run.sbatch
#
# Its particles, tags and starting table are the ones an export of the same LANE and
# SERIES gives (one conversion, tomobear.particle_sources); the setup's record
# names each stack it read. A consensus half of two such runs is refined with
# SPLIT=<project>/mra/<split> HALF=1 (or 2) and NAME, the split written by
# scripts/consensus_halves.py split (docs/halves_from_runs.md), with the schedule's
# variables; the particles, their starting poses, the seed and the reference come from
# the split, and the run is beside it. A lane's MRA (docs/mra_in_lanes.md) is submitted by
# scripts/submit_lanes.py as the lane's stage that runs mra, with CONFIG (the lane file),
# SOURCE (its project), SERIES, NAME and CONFIG_SHA256: every setting is the lane's [mra]
# over the defaults, read by scripts/mra_port_run.py --config, which refuses a lane file
# changed since the submission; none of the setup's variables is read, and the report
# draws the template the lane's picks were matched with. The rest of this header says
# EXPORT where SOURCE works the same. Dynamo takes no part. The job makes the run's plan from EXPORT and those variables
# with the pipeline's setup (tomobear.mra_setup; until 2026-11-02 Dynamo's,
# scripts/dynamo_mra_setup.m, ran inside this job): the same particles in each subset
# or blob seed, averaged as dynamo_average averages, the same mask and the same
# search in every iteration, but new noise in a noise seed (MATLAB's randn is not
# numpy's) and the export's own digits in the starting table, where Dynamo's were
# rounded to five; scripts/compare_mra_setup.py checks a plan against a project
# Dynamo's setup made. It then computes the plan with the port as $EXPORT/$NAME, in
# the run-record layout (docs/run_records.md): plan.json, then setup/, ite_0001/, ...,
# each with its run.json, the poses as Parquet and the maps as MRC; and writes
# $EXPORT/${NAME}_classification_report.pdf, TEMPLATE drawn in it as in Dynamo's
# reports. SHIFT_LIMIT (px of the particles' box, 3 unless given; one or one per round)
# is how far a particle may move from its shift centre, Dynamo's area_search; the
# centre is the box centre (Dynamo's area_search_modus 1) unless SHIFT_CENTRE=previous
# (modus 2, the shift the iteration starts from; one or one per round). ROUNDS,
# ITERATIONS_PER_ROUND ("1 1 1 2 3": one number or one
# per round) and REFINE_LEVELS (0 or more, one or one per round) change the schedule's
# rounds (5 for coarse_to_fine, its low-pass in equal steps from FIRST_LOWPASS to
# LAST_LOWPASS; 1 for fixed), each round's iterations (1 per round; 5 for fixed) and how
# often each iteration refines its angular grid, halving the step (2: three passes
# against the iteration's one reference). ANGULAR_STEP ("18 8 7" deg: one or one per
# round) replaces each round's step, atan(resolution / diameter), refined REFINE_LEVELS
# times from it; not with GLOBAL_STEP. Each of these is one value or one per round and
# Dynamo's own round setting of the name in brackets: LOWPASS (A, low, in place of
# FIRST_LOWPASS to LAST_LOWPASS or fixed's 16 Fourier px), HIGHPASS (Fourier px, high,
# 2 unless given), INPLANE_RANGE and INPLANE_STEP (deg, inplane_range and
# inplane_sampling, the cone's width and step unless given), REFINE_FACTOR
# (refine_factor, 2 unless given: each refinement level's range in steps of the level
# before, the step halving whatever it is) and SEARCH_BOX (px, even, dim: the box a
# round searches in, the full box unless given and the global rounds' smaller one; not
# with GLOBAL_FULL_BOX). CONE_STEPS=0 keeps each particle's axis.
# CLASSIFICATION_MASK (a file in the particles' box; Dynamo's mask_classification)
# chooses each particle's class by its correlations under that mask, computed again
# after the search; the searches and the averages keep the mask. SYMMETRY (cN or
# h[dphi,rise], one or one per round; Dynamo's sym, c1 unless given) symmetrizes each
# reference about the box's z axis before it is searched with, a helical round at the
# particles' box (GLOBAL_FULL_BOX); Dynamo's dN is not taken. EARLY_STOP=fsc ends a round once no class's
# even/odd FSC at 0.5 reaches a finer shell than its best for STOP_PATIENCE iterations
# in a row (1 unless given) and goes on with the next round; unset, every iteration is
# computed (src/tomobear/mra_stop.py). SYMMETRY_EXPANSION=4 (not Dynamo's) reads every particle four
# times, turned by 0, 90, 180 and 270 deg about the reference's z axis, through the box
# centre + SYMMETRY_AXIS_OFFSET="OX OY" px if given (scripts/rotational_symmetry.py
# reports it), for local searches only (docs/symmetry_expansion.md). ANTIALIAS=1,
# which Dynamo has no counterpart of, low-passes
# every map to the GLOBAL_ROUNDS' smaller box before shrinking it (Dynamo samples
# it without), so noise finer than that box holds does not fold into their band;
# needed from bin4 on, where a 102 px box shrunk to 30 px folded 27 times the noise
# into a 53.76 A round (2.6 times from bin8's 52 px). A run begun before 2026-11-05 in Dynamo's layout,
# $EXPORT/${NAME}_port with its settings/setup.json, is carried on in that layout
# under that name.
# AXIS_OFFSET="DX DY" (or "DX DY DZ") px, as dynamo_mra_setup.m takes it, moves every
# particle so that an axis found at the box centre + (DX, DY) on their average at the
# starting poses (scripts/rotational_symmetry.py reports it) lands on the box's z axis,
# which SYMMETRY turns about. GPUS, Dynamo's own GPU setting, is refused here: the port
# searches on every GPU the job has. A NAME that Dynamo has a project of in EXPORT, or a setup
# under way (its ${NAME}_seeds and the rest), is refused for a new run: that
# project's port run is made and carried on with PROJECT, below.
#
# A job that runs out of time, or stops, is submitted again as it was: the plan is
# made again from the same variables and must be the run's (each finished node's
# run.json holds the fingerprint of what it was computed from: the setup's variables
# and the export's table and manifest, each iteration's search), and the port carries
# on after its last finished node; a node of another plan is refused. (A run in
# Dynamo's layout is checked as it was: seeds and mask to float32's last bits, the
# starting table and every finished iteration's search exactly, `iteration N ok` in
# its log.txt.) Every iteration starts from what the
# one before it wrote, as Dynamo's do, so the run ends as an unstopped one would:
# g2atan2's first job ran out of time in iteration 2 (2026-10-29), the next carried
# it on from iteration 1 and agreed with Dynamo's g2atan as the unstopped mirror
# did, iteration by iteration. A run that finished is only reported again.
#
# One job at a time on a run. The job holds a lock on <run>.lock, beside the run
# folder ($NAME.lock for a new run: the lock scripts/dynamo_mra_mdc.sbatch takes for a
# Dynamo project of that NAME, so neither starts while the other runs), from the
# setup to the report
# (scripts/hold_run_lock.py). A second job of the same run, started while the
# first is on it, stops at once with REFUSED, the first job's number, node and
# start, having run nothing; one that waited in the queue and starts after the
# first has ended carries the run on. (On 2026-10-29 two jobs carrying g2atan2 on,
# submitted a minute apart, computed iterations 2-5 into the same files for two
# hours; the folder held one run in the end only because both computed the same
# numbers.) On max (2026-10-30) the lock kept out a job on another node (see
# scripts/dynamo_mra_mdc.sbatch, which locks with the same holder), and a port job
# on maxg22 ran itself again under its lock from SLURM's copy of this script.
#
# Or PROJECT=<a Dynamo project>, set up or computed (instead of EXPORT): the port
# runs it again beside it as <project>_port (NAME names it otherwise), and when
# Dynamo computed the project, compares the two iteration by iteration and their
# classes with chance levels; so were the mirrors of cone5, g2full and g2atan made:
#
#   PROJECT=outputs/ryr1/dynamo/bin8-2x-pad/mra_pad_ssn_g2atan \
#       sbatch --export=ALL --job-name=mra_pad_ssn_g2atan_port scripts/mra_port_run.sbatch
#
# DEVICE (cuda), DTYPE (float32) and PER_GPU (processes sharing each GPU, 1) pass
# through; fewer cards with --gres=gpu:a40:1, and more time with it. DEVICE=numpy
# runs the numpy kernel on the job's CPUs instead.
#
# Measured on A40s (RyR1 bin8, 2,384 particles, 3 channels, box 52). g2atan
# (mra_pad_ssn_g2atan_port, 2026-10-28, four cards): the two 360 deg rounds at dim
# 30 and 34 took 51 and 105 minutes, the three cones 3.4 minutes each, 2 h 48 min
# in all, against Dynamo's 30 h 20 min on 32 cores; a card searched a candidate in
# 0.077 ms at dim 30, 0.106 ms at dim 34 and 0.26-0.28 ms at the full box
# (full_g1; g2full_port, its global rounds at 52, 7.7 h on four cards). One card
# would take about 10.7 h for g2atan. About 1.5 minutes of every iteration are
# outside the search, the class averages on the main process's one CPU. The
# particles are held in memory as float64 (2,384 at box 52 take 2.7 GB). The
# cards' clocks and load are sampled once a minute into
# slurm-<job name>-<job id>-gpus.csv and summarized at the end: on g2atan every
# busy sample held 1740 MHz.

set -euo pipefail
# Python's lines reach this job's log as they are printed, the port's one per
# finished iteration among them. Printing into a file, as into a Slurm log, Python
# otherwise holds them until it exits, and loses them when killed: measured on the
# Mac on 25 November 2026, a line printed by a running process was in its file
# only with this set, and after a SIGTERM, as at a time limit, only with it too.
export PYTHONUNBUFFERED=1

# This script, to run again under the run's lock below: SLURM runs a copy of it,
# by an absolute path in its spool; run by hand, it is found from here.
script=$0
[[ "$script" = /* ]] || script=$PWD/$script
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f scripts/mra_port_run.py ]] || { echo "submit from the repo root" >&2; exit 1; }
if [[ -n "${SOURCE:-}" || -n "${EXPORT:-}" || -n "${SPLIT:-}" ]]; then
    given=0
    for variable in SOURCE EXPORT SPLIT PROJECT; do
        if [[ -n "${!variable:-}" ]]; then given=$((given + 1)); fi
    done
    if (( given > 1 )); then
        echo "give SOURCE, EXPORT or SPLIT, with NAME, for a new run, or PROJECT; one of them" >&2
        exit 1
    fi
    : "${NAME:?set NAME to the name of the run}"
    if [[ -n "${SPLIT:-}" ]]; then
        : "${HALF:?set HALF to 1 or 2, the half of the split to refine}"
        if [[ -n "${SEEDS:-}${REFERENCE:-}" ]]; then
            echo "a half's seed is its split's start_reference.mrc; leave SEEDS and REFERENCE out" >&2
            exit 1
        fi
    elif [[ -n "${CONFIG:-}" ]]; then
        # A lane's MRA: every setting is the lane's [mra], read by mra_port_run.py.
        [[ -n "${SOURCE:-}" ]] || { echo "a lane's MRA (CONFIG) needs SOURCE, the lane's project" >&2; exit 1; }
        for variable in LANE DECOY_LANE SEEDS REFERENCE SCHEDULE FIRST_LOWPASS LAST_LOWPASS \
                DIAMETER LOWPASS_STEPS MASK_RADIUS MASK_EDGE MASK_FILE GLOBAL_ROUNDS \
                GLOBAL_STEP GLOBAL_FULL_BOX CONE_STEPS SHIFT_LIMIT ANTIALIAS DATA_FOLDER \
                SYMMETRY_EXPANSION SYMMETRY_AXIS_OFFSET ROUNDS ITERATIONS_PER_ROUND \
                REFINE_LEVELS EARLY_STOP STOP_PATIENCE ANGULAR_STEP LOWPASS HIGHPASS \
                INPLANE_RANGE INPLANE_STEP REFINE_FACTOR SEARCH_BOX SHIFT_CENTRE \
                CLASSIFICATION_MASK SYMMETRY AXIS_OFFSET; do
            if [[ -n "${!variable:-}" ]]; then
                echo "REFUSED: $variable is set, but a lane's MRA takes its settings from" \
                     "[mra] in $CONFIG; unset it" >&2
                exit 1
            fi
        done
    else
        : "${SEEDS:?set SEEDS, e.g. SEEDS=\"subset subset noise\", to set the run up}"
    fi
    if [[ -n "${GPUS:-}" ]]; then
        echo "GPUS is Dynamo's own GPU setting; the port searches on every GPU of the job" \
             "(--gres=gpu:a40:N)" >&2
        exit 1
    fi
    if [[ -n "${SPLIT:-}" ]]; then
        # A half is refined beside its split, in <project>/mra.
        name=$NAME
        run=$(dirname "$SPLIT")/$name
    elif [[ -n "${SOURCE:-}" ]]; then
        : "${SERIES:?set SERIES to the tilt-series to read, in order, e.g. SERIES=\"TS_01 TS_43\"}"
        name=$NAME
        run=$SOURCE/mra/$name
        mkdir -p "$SOURCE/mra"
    # A run begun in Dynamo's layout before 2026-11-05 is carried on in it, under its
    # name; every other run is NAME, in the run-record layout.
    elif [[ -f "$EXPORT/${NAME}_port/settings/setup.json" && ! -e "$EXPORT/$NAME/plan.json" ]]
    then
        name=${NAME}_port
        run=$EXPORT/$name
    else
        name=$NAME
        run=$EXPORT/$name
    fi
else
    : "${PROJECT:?set PROJECT to a Dynamo project, or EXPORT and NAME for a new run}"
    name=${NAME:-$(basename "$PROJECT")_port}
    run=$(dirname "$PROJECT")/$name
fi
# The rest of the job runs again under the run's lock, the setup, the port and the
# report: a second job of the same run stops here, naming the first. The pipeline's
# env only gives the lock its python here; the job activates it after.
if [[ "${MRA_PORT_RUN_LOCK:-}" != "$run.lock" ]]; then
    export MRA_PORT_RUN_LOCK=$run.lock
    holder=$(source scripts/activate_env.sh > /dev/null && command -v python) \
        || { echo "REFUSED: no pipeline env found to hold $run.lock with" >&2; exit 1; }
    exec "$holder" scripts/hold_run_lock.py "$run.lock" -- bash "$script"
fi
if [[ -n "${EXPORT:-}" && ! -f "$run/plan.json" && ! -f "$run/settings/setup.json" ]]; then
    # A new run. Dynamo's own files of the name belong to a Dynamo project, or to a
    # setup a Dynamo job is making, whose port run is PROJECT's.
    dynamo=()
    for item in "$NAME" "${NAME}_seeds" "${NAME}_fmasks" "${NAME}_tables" "${NAME}.vpr"; do
        if [[ -e "$EXPORT/$item" ]]; then dynamo+=("$item"); fi
    done
    if (( ${#dynamo[@]} )); then
        {
            echo "REFUSED: $EXPORT holds Dynamo's ${dynamo[*]}, a Dynamo project of this name"
            echo "or its setup. Its port run is made, or carried on, with PROJECT=$EXPORT/$NAME;"
            echo "a new run needs another NAME."
        } >&2
        exit 1
    fi
fi
source scripts/activate_env.sh
echo "lock        $run.lock, held by this job to its end"
echo "node        $(hostname)"
echo "gpus        ${CUDA_VISIBLE_DEVICES:-none visible}: $(nvidia-smi -L 2>&1 | paste -sd ';' -)"
echo "started     $(date -Is)"
if [[ -n "${SPLIT:-}" ]]; then
    echo "split       $SPLIT, half $HALF"
    from=(--split "$SPLIT" --half "$HALF")
elif [[ -n "${CONFIG:-}" ]]; then
    echo "lane        $CONFIG, its [mra]; project $SOURCE, series $SERIES"
    read -ra series <<< "$SERIES"
    from=(--config "$CONFIG" --source "$SOURCE" --series "${series[@]}")
    if [[ -n "${CONFIG_SHA256:-}" ]]; then from+=(--config-sha256 "$CONFIG_SHA256"); fi
    # The report draws the template the lane's picks were matched with.
    if [[ -z "${TEMPLATE:-}" ]]; then
        TEMPLATE=$(python - "$SOURCE" "$CONFIG" "${series[@]}" <<'EOF' || true
import sys
import tomllib
from pathlib import Path

from tomobear.mra_lane import lane_template

label = tomllib.loads(Path(sys.argv[2]).read_text())["lane"]["variant"]
print(lane_template(Path(sys.argv[1]), label, sys.argv[3:]) or "")
EOF
)
    fi
elif [[ -n "${SOURCE:-}" ]]; then
    echo "source      $SOURCE, label ${LANE:-none}, series $SERIES${DECOY_LANE:+, decoys $DECOY_LANE}"
    read -ra series <<< "$SERIES"
    from=(--source "$SOURCE" --seeds "$SEEDS" --series "${series[@]}")
    if [[ -n "${LANE:-}" ]]; then from+=(--lane "$LANE"); fi
    if [[ -n "${DECOY_LANE:-}" ]]; then from+=(--decoy-lane "$DECOY_LANE"); fi
elif [[ -n "${EXPORT:-}" ]]; then
    echo "export      $EXPORT, set up by the pipeline"
    from=(--export "$EXPORT" --seeds "$SEEDS")
else
    echo "project     $PROJECT"
    from=("$PROJECT")
fi
if [[ -n "${SOURCE:-}${EXPORT:-}${SPLIT:-}" ]]; then
    for pair in SCHEDULE:--schedule FIRST_LOWPASS:--first-lowpass LAST_LOWPASS:--last-lowpass \
            DIAMETER:--diameter LOWPASS_STEPS:--lowpass-steps MASK_RADIUS:--mask-radius \
            MASK_EDGE:--mask-edge MASK_FILE:--mask-file REFERENCE:--reference \
            GLOBAL_ROUNDS:--global-rounds GLOBAL_STEP:--global-step CONE_STEPS:--cone-steps \
            SHIFT_LIMIT:--shift-limit DATA_FOLDER:--data-folder \
            SYMMETRY_EXPANSION:--symmetry-expansion ROUNDS:--rounds \
            ITERATIONS_PER_ROUND:--iterations-per-round REFINE_LEVELS:--refine-levels \
            EARLY_STOP:--early-stop STOP_PATIENCE:--stop-patience \
            ANGULAR_STEP:--angular-step LOWPASS:--lowpass HIGHPASS:--highpass \
            INPLANE_RANGE:--inplane-range INPLANE_STEP:--inplane-step \
            REFINE_FACTOR:--refine-factor SEARCH_BOX:--search-box SHIFT_CENTRE:--shift-centre \
            CLASSIFICATION_MASK:--classification-mask SYMMETRY:--symmetry; do
        variable=${pair%%:*}
        if [[ -n "${!variable:-}" ]]; then from+=("${pair#*:}" "${!variable}"); fi
    done
    if [[ -n "${SYMMETRY_AXIS_OFFSET:-}" ]]; then
        read -r -a offset <<< "$SYMMETRY_AXIS_OFFSET"
        from+=(--symmetry-axis-offset "${offset[@]}")
    fi
    if [[ -n "${AXIS_OFFSET:-}" ]]; then
        read -r -a offset <<< "$AXIS_OFFSET"
        from+=(--axis-offset "${offset[@]}")
    fi
    case "${GLOBAL_FULL_BOX:-}" in
        "" | 0 | false) ;;
        *) from+=(--global-full-box) ;;
    esac
    case "${ANTIALIAS:-}" in
        "" | 0 | false) ;;
        *) from+=(--antialias) ;;
    esac
fi
echo "port run    $run"
cards="slurm-${SLURM_JOB_NAME:-mra_port_run}-${SLURM_JOB_ID:-local}-gpus.csv"
nvidia-smi --format=csv,noheader,nounits -l 60 \
    --query-gpu=timestamp,index,clocks.sm,clocks.max.sm,utilization.gpu,temperature.gpu,power.draw \
    > "$cards" 2>&1 &
sampler=$!
python scripts/mra_port_run.py "${from[@]}" --name "$name" --device "${DEVICE:-cuda}" \
    --dtype "${DTYPE:-float32}" --per-gpu "${PER_GPU:-1}" --workers "${SLURM_CPUS_PER_TASK:-1}"
{ kill "$sampler" && wait "$sampler"; } 2>/dev/null || true
echo "finished    $(date -Is)"
# The samples taken while a card was at least half busy: did it hold its clock?
awk -F', ' '$2 ~ /^[0-9]+$/ && $5 + 0 >= 50 {
        g = $2; n[g]++; clock[g] += $3; busy[g] += $5; top[g] = $4 + 0
        if (!(g in low) || $3 + 0 < low[g]) low[g] = $3 + 0
        if ($6 + 0 > hot[g]) hot[g] = $6 + 0
        if ($7 + 0 > watts[g]) watts[g] = $7 + 0
    }
    END {
        for (g in n) printf "gpu %s, %d samples while busy: SM clock %.0f MHz on average, " \
            "%d at the lowest, %d its top; %.0f%% busy; up to %d C and %.0f W\n", g, n[g],
            clock[g] / n[g], low[g], top[g], busy[g] / n[g], hot[g], watts[g]
    }' "$cards" | sort || echo "no gpu summary" >&2
echo "gpu samples $cards"
if [[ -n "${PROJECT:-}" ]] \
        && compgen -G "$PROJECT/results/ite_*/averages/refined_table_ref_*_ite_*.tbl" > /dev/null; then
    python scripts/compare_dynamo_classes.py "$PROJECT" "$run" || echo "no class comparison" >&2
fi
report_options=()
[[ -n "${TEMPLATE:-}" ]] && report_options+=(--template "$TEMPLATE")
if python scripts/dynamo_classification_report.py "$run" \
        ${report_options[@]+"${report_options[@]}"}; then
    echo "report      ${run}_classification_report.pdf"
else
    echo "no report; write it with: python scripts/dynamo_classification_report.py $run" \
         "${TEMPLATE:+--template $TEMPLATE}" >&2
fi
