#!/bin/bash
# Submit the embedding jobs of the metatoken integration test (embed_metatoken_modes.lsf; FARM_metatoken.md, sections 9
# and 12) on the tiger head node: one job per registered run of the phase (1a: the 9 runs, NONE for no_metatk and PAD
# for base and metatoken_dropout; 1b: the 6 token runs, the keep modes) that still has an incomplete (cell set, mode)
# (embed_metatoken_modes.py --dry_run; complete runs are skipped), each on one GPU of the pinned model GPU_MODEL.
# A run is not submitted while bjobs lists an unfinished mtk_embed_<run_name>_<phase> job, or when bjobs fails (the
# guard of FARM_corpus_eval.md, section 1). The GPU jobs never touch the running xhs1022 scoring jobs (other names).
#
# Usage: bash submit_metatoken_embeddings.sh ENV_FILE PHASE [RUN_NAMES]
#   ENV_FILE: metatoken_integration.env; PHASE: 1a or 1b; RUN_NAMES: manifest run names, comma-separated (default: all
#   runs of the phase), e.g. base_rep1,no_metatk_rep2.
# GPU_MODEL comes from the env file (set by the R1 commit) and must equal registry.yaml inference.gpu_model.
# Options (environment): CELL_SETS (default "xhs1022 h2 town cervilla"; sets that are not built are skipped by the
#   job), DRY_RUN=1 (print the bsub lines only), PYTHON (default ${ENV_PATH}/bin/python).
# Job resources: EMBED_QUEUE, EMBED_GROUP, EMBED_CORES, EMBED_MEMORY and EMBED_RUN_LIMIT of the env file, where a value
#   set in the submitting shell wins (EMBED_MEMORY=128G after TERM_MEMLIMIT, EMBED_RUN_LIMIT=12:00 after TERM_RUNLIMIT;
#   FARM_metatoken.md, section 9); unset, the #BSUB values of embed_metatoken_modes.lsf (inference, s10396, 12, 64G,
#   6:00). They go to bsub as -q, -G, -n, -M with -R, and -W, which override the .lsf's #BSUB lines.
# Exit status 1 if a run was refused (unfinished job, bjobs or dry run failed).

set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ] || [ ! -f "$1" ] || { [ "$2" != 1a ] && [ "$2" != 1b ]; }; then
    echo "Usage: bash submit_metatoken_embeddings.sh ENV_FILE 1a|1b [RUN_NAMES]  (ENV_FILE: metatoken_integration.env)" >&2
    exit 1
fi
PHASE="$2"
RUN_NAMES="${3:-}"
ENV_FILE_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
COMMAND_LINE_CELL_SETS="${CELL_SETS:-}"
source "${ENV_FILE_PATH}"
cd "$(dirname "${BASH_SOURCE[0]}")"
CELL_SETS="${COMMAND_LINE_CELL_SETS:-xhs1022 h2 town cervilla}"
PYTHON="${PYTHON:-${ENV_PATH}/bin/python}"
if [ -z "${GPU_MODEL:-}" ]; then
    echo "ERROR: GPU_MODEL is empty in ${ENV_FILE_PATH}: the R1 commit sets it (farm check I-4) together with registry.yaml inference.gpu_model." >&2
    exit 1
fi
REGISTRY_GPU_MODEL=$("${PYTHON}" -c "import sys, yaml; print((yaml.safe_load(open(sys.argv[1]))['inference'] or {}).get('gpu_model') or '')" "${REGISTRY_FILE_PATH}")
if [ "${GPU_MODEL}" != "${REGISTRY_GPU_MODEL}" ]; then
    echo "ERROR: GPU_MODEL '${GPU_MODEL}' of ${ENV_FILE_PATH} differs from registry.yaml inference.gpu_model '${REGISTRY_GPU_MODEL}'." >&2
    exit 1
fi
# The job resources (EMBED_* of the env file or the submitting shell; unset, the #BSUB values of the .lsf). A malformed
# value stops here, before any job is submitted.
EMBED_QUEUE="${EMBED_QUEUE:-inference}"; EMBED_GROUP="${EMBED_GROUP:-s10396}"; EMBED_CORES="${EMBED_CORES:-12}"
EMBED_MEMORY="${EMBED_MEMORY:-64G}"; EMBED_RUN_LIMIT="${EMBED_RUN_LIMIT:-6:00}"
for CHECK in "EMBED_QUEUE ^[A-Za-z0-9_.-]+$" "EMBED_GROUP ^[A-Za-z0-9_.-]+$" "EMBED_CORES ^[1-9][0-9]*$" \
        "EMBED_MEMORY ^[1-9][0-9]*([KMGTkmgt][Bb]?)?$" "EMBED_RUN_LIMIT ^([0-9]+:)?[0-9]+$"; do
    NAME="${CHECK%% *}"
    PATTERN="${CHECK#* }"
    if ! [[ "${!NAME}" =~ ${PATTERN} ]]; then
        echo "ERROR: ${NAME}='${!NAME}' is not a bsub value (e.g. EMBED_MEMORY=128G, EMBED_RUN_LIMIT=12:00)." >&2
        exit 1
    fi
done
RES_REQ="select[mem>${EMBED_MEMORY}] rusage[mem=${EMBED_MEMORY}] span[hosts=1]"
RESOURCES=(-q "${EMBED_QUEUE}" -G "${EMBED_GROUP}" -n "${EMBED_CORES}" -M "${EMBED_MEMORY}" -R "${RES_REQ}"
           -W "${EMBED_RUN_LIMIT}")

# The registered runs of the phase ("<run name> <run id>" lines)
read -ra MANIFESTS <<< "${MANIFEST_FILE_PATHS}"
RUNS=$("${PYTHON}" - "${REGISTRY_FILE_PATH}" "${PHASE}" "${RUN_NAMES}" "${MANIFESTS[@]}" <<'PY'
import sys
sys.path.insert(0, '.')
import metatoken_cellsets as mc

registry_path, phase, wanted, manifests = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
registry = mc.load_registry(registry_path)
runs = mc.registered_runs(registry, mc.read_manifests(manifests))
arms = [arm for arm, spec in registry['modes'][phase].items() if arm != 'check' and spec]
runs = [run for run in runs if run['arm'] in arms]
if wanted:
    names = [name for name in wanted.split(',') if name]
    unknown = sorted(set(names) - {run['run_name'] for run in runs})
    if unknown:
        sys.exit(f'ERROR: {unknown} are not registered runs of phase {phase}: {[run["run_name"] for run in runs]}')
    runs = [run for run in runs if run['run_name'] in names]
for run in runs:
    print(run['run_name'], run['run_id'])
PY
)
if [ -z "${RUNS}" ]; then
    echo "No registered run in phase ${PHASE}."
    exit 0
fi

MANIFEST_ARGS=()
for MANIFEST in "${MANIFESTS[@]}"; do
    MANIFEST_ARGS+=(--manifest_file_path "${MANIFEST}")
done
read -ra SET_ARGS <<< "${CELL_SETS}"
mkdir -p ../../logs/inference/metatoken_integration
SUBMITTED=0 COMPLETE=0 REFUSED=0
while read -r RUN_NAME RUN_ID; do
    JOB_NAME="mtk_embed_${RUN_NAME}_${PHASE}"
    if { bjobs -o stat -noheader -J "${JOB_NAME}" 2>&1 < /dev/null || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then
        echo "${RUN_NAME}: refused, a ${JOB_NAME} job is unfinished (or bjobs failed)"
        REFUSED=$((REFUSED + 1))
        continue
    fi
    if ! OUT=$(TERRA_SRC="${TERRA_EVAL_SRC}" PYTHONPATH="${TERRA_EVAL_SRC}${PYTHONPATH:+:${PYTHONPATH}}" \
            "${PYTHON}" embed_metatoken_modes.py --registry "${REGISTRY_FILE_PATH}" --mi_root "${MI_ROOT}" \
            "${MANIFEST_ARGS[@]}" --run_id "${RUN_ID}" --phase "${PHASE}" --cell_sets "${SET_ARGS[@]}" \
            --expected_gpu "${GPU_MODEL}" --expected_terra_commit "${EXPECTED_TERRA_COMMIT}" --dry_run 2>&1 < /dev/null); then
        echo "${RUN_NAME}: refused, the dry run of ${RUN_ID} failed:"
        echo "${OUT}" | tail -n 5 | sed 's/^/    /'
        REFUSED=$((REFUSED + 1))
        continue
    fi
    INCOMPLETE=$(echo "${OUT}" | sed -n 's/^DRY_RUN .*: \([0-9][0-9]*\) incomplete, .*$/\1/p')
    if [ -z "${INCOMPLETE}" ]; then
        echo "${RUN_NAME}: refused, no DRY_RUN summary in the dry run of ${RUN_ID}"
        REFUSED=$((REFUSED + 1))
        continue
    fi
    if [ "${INCOMPLETE}" = 0 ]; then
        echo "${RUN_NAME}: complete (phase ${PHASE}), skipped"
        COMPLETE=$((COMPLETE + 1))
        continue
    fi
    # CELL_SETS holds spaces: it reaches the job through the submission environment (-env all), as the repo's
    # runbooks pass such values, not inside the comma-separated -env list
    GPU_SPEC="num=1:gmodel=${GPU_MODEL}:mode=exclusive_process:block=yes"
    ENV_SPEC="all,MI_ENV_FILE_PATH=${ENV_FILE_PATH},RUN_ID=${RUN_ID},PHASE=${PHASE}"
    echo "${RUN_NAME}: ${INCOMPLETE} incomplete (cell set, mode) pairs"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        # The bsub line as submitted (the -R value in quotes)
        printf 'DRY_RUN: CELL_SETS="%s" bsub -J %s' "${CELL_SETS}" "${JOB_NAME}"
        for WORD in "${RESOURCES[@]}"; do
            case "${WORD}" in *" "*) printf ' "%s"' "${WORD}" ;; *) printf ' %s' "${WORD}" ;; esac
        done
        printf ' -gpu "%s" -env "%s" < embed_metatoken_modes.lsf\n' "${GPU_SPEC}" "${ENV_SPEC}"
    else
        CELL_SETS="${CELL_SETS}" bsub -J "${JOB_NAME}" "${RESOURCES[@]}" -gpu "${GPU_SPEC}" -env "${ENV_SPEC}" \
            < embed_metatoken_modes.lsf
    fi
    SUBMITTED=$((SUBMITTED + 1))
done <<< "${RUNS}"
echo "Phase ${PHASE}: submitted ${SUBMITTED}$([ "${DRY_RUN:-0}" = "1" ] && echo ' (DRY_RUN: printed only)'), complete ${COMPLETE}, refused ${REFUSED}"
if [ "${REFUSED}" -gt 0 ]; then
    exit 1
fi
