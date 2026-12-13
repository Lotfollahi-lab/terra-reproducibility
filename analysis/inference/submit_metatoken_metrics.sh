#!/bin/bash
# Submit the metric jobs of the metatoken integration test (metatoken_integration_metrics.lsf, farm22 CPU) for one
# stage: one job per run of the stage (a0: the A0 runs no_metatk; 1a, 1b: the token runs base and metatoken_dropout;
# the registered seeds of each arm in the manifests), but only when
#   - the run's required (cell set, mode) embedding records are complete (they exist, match the cell set's record,
#     modes.json, the registry's TERRA commit, batch size and GPU, the run's checkpoint and training genes, the hook
#     check passed and so did the MONCHECK / IDCHECK of the job record that wrote them), and every cell set is still
#     the one its sections table gives (else the set must be rebuilt: waiting);
#   - its MI_ROOT/metrics/<run id>/complete_<stage>.json is absent or stale (embedding records, rows, contrasts or the
#     mechanism changed: e.g. the cervilla cell set was added);
#   - bjobs lists no unfinished job mtk_metrics_<run name>_<stage> (bjobs failing stops the script).
# No LSF dependency on the embedding jobs: they run on tiger, another cluster; rerun this script once they are done.
#
# Usage (farm22 head node, from the export): bash submit_metatoken_metrics.sh metatoken_integration.env <a0|1a|1b> [RUNS]
#   RUNS: comma-separated run names (manifest run_name, e.g. no_metatk_rep1) or run ids (default: all of the stage).
# Options (environment): DRY_RUN=1 prints the run states and the bsub lines only.

set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ] || [ ! -f "$1" ]; then
    echo "Usage: bash submit_metatoken_metrics.sh metatoken_integration.env <a0|1a|1b> [run_name,...]" >&2
    exit 1
fi
MI_ENV_FILE_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
STAGE="$2"
RUN_NAMES="${3:-}"
case "${STAGE}" in
    a0|1a|1b) ;;
    *) echo "ERROR: stage ${STAGE}: use a0, 1a or 1b." >&2; exit 1 ;;
esac
# shellcheck disable=SC1090
source "${MI_ENV_FILE_PATH}"
cd "$(dirname "${BASH_SOURCE[0]}")"  # the jobs run metatoken_integration_metrics.py from here
for NAME in MI_ROOT REGISTRY_FILE_PATH MANIFEST_FILE_PATHS ENV_PATH CPU_QUEUE CPU_GROUP; do
    if [ -z "${!NAME:-}" ]; then
        echo "ERROR: ${NAME} is not set in ${MI_ENV_FILE_PATH}." >&2
        exit 1
    fi
done

# One line per run of the stage: run name, run id, state (ready / complete / waiting), detail
STATES=$("${ENV_PATH}/bin/python" - "${REGISTRY_FILE_PATH}" "${MI_ROOT}" "${STAGE}" "${RUN_NAMES}" \
    ${MANIFEST_FILE_PATHS} <<'PY'
import sys

from metatoken_integration_metrics import (STAGE_ARMS, Refusal, load_registry, metatoken_runs, read_manifests,
                                           stage_status)

registry_path, mi_root, stage, names = sys.argv[1:5]
try:
    registry = load_registry(registry_path)
    runs = metatoken_runs(registry, read_manifests(sys.argv[5:]), arms=STAGE_ARMS[stage])
except Refusal as error:
    sys.exit(f"ERROR: {error}")
if registry.get("status") not in ("registered", "calibrated"):
    sys.exit(f"ERROR: registry status {registry.get('status')!r}: the metric jobs need status registered or calibrated")
wanted = [name.strip() for name in names.split(",") if name.strip()]
known = {run["run_name"] for run in runs} | {run["run_id"] for run in runs}
unknown = [name for name in wanted if name not in known]
if unknown:
    sys.exit(f"ERROR: {unknown} are not runs of stage {stage}: {', '.join(sorted(r['run_name'] for r in runs))}")
if not runs:
    sys.exit(f"ERROR: no run of stage {stage} in the manifests")
for run in runs:
    if wanted and run["run_name"] not in wanted and run["run_id"] not in wanted:
        continue
    state, detail = stage_status(registry, mi_root, run, stage, registry_path=registry_path)
    detail = " ".join(str(detail).split())
    print(f"{run['run_name']}\t{run['run_id']}\t{state}\t{detail}")
PY
)

mkdir -p ../../logs/inference/metatoken_integration
SUBMITTED=0
while IFS=$'\t' read -r RUN_NAME RUN_ID STATE DETAIL; do
    if [ -z "${RUN_NAME}" ]; then
        continue
    fi
    if [ "${STATE}" != "ready" ]; then
        echo "${RUN_NAME} (${RUN_ID}): ${STATE} (${DETAIL})"
        continue
    fi
    JOB_NAME="mtk_metrics_${RUN_NAME}_${STAGE}"
    # bjobs exits non-zero when no job matches; any other failure stops here (a queued job would be submitted twice)
    BJOBS_STATUS=0
    BJOBS_OUTPUT=$(bjobs -J "${JOB_NAME}" -o "stat" -noheader 2>&1) || BJOBS_STATUS=$?
    if [ "${BJOBS_STATUS}" -ne 0 ] && ! printf '%s\n' "${BJOBS_OUTPUT}" | grep -q -i -E "is not found|no unfinished job"; then
        echo "ERROR: bjobs failed (exit code ${BJOBS_STATUS}) for ${JOB_NAME}: ${BJOBS_OUTPUT}" >&2
        exit 1
    fi
    if printf '%s\n' "${BJOBS_OUTPUT}" | grep -q -v -E "^(DONE|EXIT)$|is not found|[Nn]o unfinished job|^$"; then
        echo "${RUN_NAME} (${RUN_ID}): ${DETAIL}; a ${JOB_NAME} job is unfinished: not submitted"
        continue
    fi
    COMMAND=(bsub -J "${JOB_NAME}" -q "${CPU_QUEUE}" -G "${CPU_GROUP}"
             -env "all,MI_ENV_FILE_PATH=${MI_ENV_FILE_PATH},RUN_ID=${RUN_ID},STAGE=${STAGE}")
    echo "${RUN_NAME} (${RUN_ID}): ${DETAIL}; submitting ${JOB_NAME}"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf 'DRY_RUN:'
        printf ' %q' "${COMMAND[@]}"
        printf ' < metatoken_integration_metrics.lsf\n'
    else
        "${COMMAND[@]}" < metatoken_integration_metrics.lsf
    fi
    SUBMITTED=$((SUBMITTED + 1))
done <<< "${STATES}"
echo "Stage ${STAGE}: ${SUBMITTED} job(s) $([ "${DRY_RUN:-0}" = "1" ] && echo "to submit (DRY_RUN)" || echo submitted)."
