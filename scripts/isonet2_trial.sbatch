#!/bin/bash
#SBATCH --job-name=isonet2-trial
#SBATCH --output=slurm-%x-%j.log
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#
# A run of the IsoNet2 step (docs/isonet2_backend.md, "Order of work"). It
# trains one network on the tomograms of SERIES and restores each, then prints
# what to check: the STAR IsoNet2 was given (tilt range, defocus), the method and
# flip it was told, and which side of the wedge was filled. With the defaults it
# is the short trial on full tomograms, not a control against the paper.
#
# METHOD=isonet2-n2n trains on the even and odd half tomograms instead; HALVES=1
# makes them first (reconstruct-halves, needs IMOD: IMOD_DIR, or tilt on PATH).
#
# Submit from the root of the clone that holds the project, with the tomobear
# env active. TOMOBEAR_SRC names the src folder of a checkout of branch isonet2,
# whose code this job runs:
#   TOMOBEAR_SRC=../tomobear-isonet2/src PROJECT=outputs/chlamy VARIANT=bin8 \
#   NAME=trial-p1-bin8 SERIES="<series> [<series> ...]" \
#   sbatch ../tomobear-isonet2/scripts/isonet2_trial.sbatch
# Optional: EPOCHS (10), SAVE_INTERVAL (10), SUBTOMOS (per tomogram; default
# 3000 over the number of series), ISONET2_MODULE (envs/isonet/v2.0-cu12.1),
# OVERWRITE=1 (train, restore and make halves again under the same NAME),
# METHOD (isonet2), MW_WEIGHT (IsoNet2's -1), CUBE (96), HALVES=1.

# Empty arrays are expanded as ${A[@]+"${A[@]}"}: bash before 4.4 calls a
# plain "${A[@]}" of an empty array unbound under set -u.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?not running under Slurm}
cd "$REPO"
: "${TOMOBEAR_SRC:?name the src folder of a checkout of branch isonet2}"
: "${PROJECT:?}" "${NAME:?}" "${SERIES:?}"
TOMOBEAR_SRC=$(cd "$TOMOBEAR_SRC" && pwd)
[[ -f "$TOMOBEAR_SRC/tomobear/backends/isonet2.py" ]] \
    || { echo "$TOMOBEAR_SRC has no IsoNet2 step: not a checkout of branch isonet2" >&2; exit 1; }
SCRIPTS=$(dirname "$TOMOBEAR_SRC")/scripts

source "$SCRIPTS/activate_env.sh"
TOMOBEAR=$(command -v tomobear)
PY=$(command -v python)

if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        [[ -f "$init" ]] && { set +u; source "$init"; set -u; break; }
    done
fi
set +u
module load "${ISONET2_MODULE:-envs/isonet/v2.0-cu12.1}"
set -u
# After the module, which may set PYTHONPATH itself.
export PYTHONPATH="$TOMOBEAR_SRC${PYTHONPATH:+:$PYTHONPATH}"

echo "== environment"
echo "host:          $(hostname)   job $SLURM_JOB_ID   GPUs ${CUDA_VISIBLE_DEVICES:-none}"
echo "code:          $TOMOBEAR_SRC at $(git -C "$TOMOBEAR_SRC" log -1 --format='%h, %cd' --date=short)," \
     "$(git -C "$TOMOBEAR_SRC/.." status --porcelain | wc -l | tr -d ' ') files uncommitted"
echo "tomobear from: $("$PY" -c 'import tomobear; print(tomobear.__file__)')"
"$PY" -c 'import tomobear, sys; sys.exit(not tomobear.__file__.startswith(sys.argv[1]))' \
    "$TOMOBEAR_SRC" || { echo "tomobear is not imported from TOMOBEAR_SRC" >&2; exit 1; }
ISONET=$(command -v isonet.py) || { echo "isonet.py not on PATH after the module" >&2; exit 1; }
read -r SHEBANG < "$ISONET"
INTERPRETER=${SHEBANG#\#!}
echo "isonet.py:     $ISONET"
echo "its python:    $INTERPRETER -> $($INTERPRETER -c 'import sys; print(sys.executable)')"
$INTERPRETER -c 'import torch; print("its torch:    ", torch.__version__, "cuda", torch.cuda.is_available())'
nvidia-smi -L

METHOD=${METHOD:-isonet2}
if [[ "${HALVES:-0}" == 1 ]]; then
    if [[ -n "${IMOD_DIR:-}" ]]; then
        set +u; source "$IMOD_DIR/IMOD-linux.sh"; set -u
    fi
    command -v tilt >/dev/null || { echo "HALVES=1 needs IMOD: set IMOD_DIR or put tilt on PATH" >&2; exit 1; }
    echo "imod tilt:     $(command -v tilt)"
fi

MANIFESTS=()
for series in $SERIES; do MANIFESTS+=(--manifest "$PROJECT/manifests/$series.json"); done
VARIANT_ARGS=(); [[ -n "${VARIANT:-}" ]] && VARIANT_ARGS=(--variant "$VARIANT")
SUBTOMO_ARGS=(); [[ -n "${SUBTOMOS:-}" ]] && SUBTOMO_ARGS=(--subtomos-per-tomogram "$SUBTOMOS")
OVERWRITE_ARGS=(); [[ "${OVERWRITE:-0}" == 1 ]] && OVERWRITE_ARGS=(--overwrite)
TRAIN_ARGS=(--method "$METHOD")
[[ -n "${MW_WEIGHT:-}" ]] && TRAIN_ARGS+=(--mw-weight "$MW_WEIGHT")
[[ -n "${CUBE:-}" ]] && TRAIN_ARGS+=(--cube-size "$CUBE")

if [[ "${HALVES:-0}" == 1 ]]; then
    echo "== half tomograms"
    for series in $SERIES; do
        SECONDS=0
        "$TOMOBEAR" reconstruct-halves --manifest "$PROJECT/manifests/$series.json" \
            --registry "$PROJECT/artifacts.json" ${VARIANT_ARGS[@]+"${VARIANT_ARGS[@]}"} \
            ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}
        echo "$series took ${SECONDS} s"
    done
fi

echo "== train"
SECONDS=0
"$TOMOBEAR" train-restoration ${MANIFESTS[@]+"${MANIFESTS[@]}"} \
    --registry "$PROJECT/artifacts.json" --out "$PROJECT" --name "$NAME" \
    ${VARIANT_ARGS[@]+"${VARIANT_ARGS[@]}"} \
    --epochs "${EPOCHS:-10}" --save-interval "${SAVE_INTERVAL:-10}" \
    ${SUBTOMO_ARGS[@]+"${SUBTOMO_ARGS[@]}"} "${TRAIN_ARGS[@]}" \
    --isonet2-gpu-id 0 --ncpus "${SLURM_CPUS_PER_TASK:-8}" \
    ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}
echo "training took ${SECONDS} s"
echo "== what IsoNet2 was given ($PROJECT/restoration_models/$NAME/tomograms.star)"
cat "$PROJECT/restoration_models/$NAME/tomograms.star"
grep -m 1 -o -E -- "--method [^ ]+|--CTF_mode [^ ]+|--isCTFflipped [^ ]+|--mw_weight [^ ]+|--cube_size [^ ]+|--mixed_precision [^ ]+" \
    "$PROJECT/restoration_models/$NAME/refine.log" || true

echo "== restore"
for series in $SERIES; do
    SECONDS=0
    "$TOMOBEAR" restore-tomogram --manifest "$PROJECT/manifests/$series.json" \
        --registry "$PROJECT/artifacts.json" --out "$PROJECT" \
        --model "isonet2_model:$NAME" ${VARIANT_ARGS[@]+"${VARIANT_ARGS[@]}"} --isonet2-gpu-id 0 \
        ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}
    echo "$series took ${SECONDS} s"
done

echo "== which side of the wedge was filled"
"$PY" "$SCRIPTS/isonet2_wedge_fill.py" --registry "$PROJECT/artifacts.json" \
    --model "isonet2_model:$NAME"
