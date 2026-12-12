#!/bin/bash
# Submit the evaluation job array of the corpus ablation campaign on labelled held-out data
# (evaluate_corpus_ablation_array.lsf): one element per manifest row that has finished training (training_complete),
# is not evaluated yet (no evaluation_complete in <EVAL_ARTIFACT_FOLDER_PATH>/<variant>/<run id>), is not pending or
# running in an evaluation array of the same campaign and data (elements <tag>_eval_<EVAL_NAME>[<row>] in bjobs), and
# whose evaluation data are ready (corpus_ablation_utils.eval_dataset_path and eval_dataset_problem: for corpus rows
# the corpus-layout dataset, tokenized and checked by tokenize_corpus_eval_data.lsf for the current label files,
# unchanged since (size and modification time, else md5); for mini-corpus rows the row's mini-corpus tokenization of
# the held-out data, complete once it has TERRA's record, made from the label files as they are now (the md5s of its
# ablation_provenance.json); the label files are hashed at most once per submission), at most MAX_CONCURRENT at a
# time, one GPU each on QUEUE with group LSF_GROUP (EVAL_ENV_FILE).
# Refuses if the campaign's configs were generated from another plan, base config or corpus config, or for another
# pinned code version, as submit_corpus_ablation_array.sh does. Each element checks the evaluation data against the run
# and the label files (evaluate_ablation_run.py: the silver files the data record must be the label files as they are
# now) and the evaluation first (--check_only), and stops at once if it is up to date.
#
# Usage: bash submit_corpus_evaluation_array.sh EVAL_ENV_FILE [ROWS]
#   EVAL_ENV_FILE: e.g. datasets/corpus_eval_xhl_gse250346_1p.env (it sources the campaign's env file).
#   ROWS: manifest indices, e.g. "1-67" or "1,4,9-12", and/or names of ablation categories (every variant and replicate
#   of the category, e.g. "base,masking_ratio") or variants (e.g. "08_mask"), comma-separated (default: all); of
#   these, only rows that are trained, not evaluated, not queued and whose evaluation data are ready are submitted.
# Options (environment, or the env file; the environment takes precedence): MAX_CONCURRENT, RUN_LIMIT (bsub -W),
#   RESERVATION (bsub -U), GPU_MODEL (gmodel of the GPU request), EVAL_FP32 (1: embed in fp32), QUEUE, LSF_GROUP,
#   EVAL_CORES, EVAL_MEMORY, EVAL_GPU_MEMORY; RECHECK=1 also submits evaluated rows (each element re-evaluates its run
#   only if the evaluation is stale: changed evaluation code, TERRA version, checkpoint, embedding precision (e.g.
#   EVAL_FP32=1), label files or their contents, or evaluation data tokenized again from other silver files);
#   FORCE_EVAL=1 also submits evaluated rows and evaluates them again whatever evaluation_complete records; DRY_RUN=1
#   lists the rows with their state and prints the bsub command only. EVAL_FP32=1 alone applies only to rows not
#   evaluated yet.

set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [ ! -f "$1" ]; then
    echo "Usage: bash submit_corpus_evaluation_array.sh EVAL_ENV_FILE [ROWS]  (e.g. datasets/corpus_eval_xhl_gse250346_1p.env)" >&2
    exit 1
fi
# Launch options set on the command line take precedence over those of the env file
OPTION_NAMES="MAX_CONCURRENT RUN_LIMIT RESERVATION GPU_MODEL EVAL_FP32 QUEUE LSF_GROUP EVAL_CORES EVAL_MEMORY EVAL_GPU_MEMORY"
for NAME in ${OPTION_NAMES}; do
    if [ -n "${!NAME+x}" ]; then
        declare "COMMAND_LINE_${NAME}=${!NAME}"
    fi
done
EVAL_ENV_FILE_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
source "${EVAL_ENV_FILE_PATH}"
for NAME in ${OPTION_NAMES}; do
    SAVED="COMMAND_LINE_${NAME}"
    if [ -n "${!SAVED+x}" ]; then
        declare "${NAME}=${!SAVED}"
    fi
done
ROWS="${2:-}"
cd "$(dirname "${BASH_SOURCE[0]}")"  # the jobs run evaluate_ablation_run.py from here

for NAME in EXPERIMENT_TAG ARTIFACT_FOLDER_PATH PLAN_FILE_PATH BASE_CONFIG_FILE_PATH CORPUS_CONFIG_FILE_PATH CODE_PATH \
    ENV_PATH DATA_DIRECTORY_PATH EVAL_NAME LABEL_KEYS UNASSIGNED_LABEL METATOKEN_MODES EVAL_CORPUS_DATASET_PATH \
    EVAL_ARTIFACT_FOLDER_PATH QUEUE LSF_GROUP MAX_CONCURRENT EVAL_CORES EVAL_MEMORY EVAL_GPU_MEMORY; do
    if [ -z "${!NAME:-}" ]; then
        echo "ERROR: ${NAME} is not set in ${EVAL_ENV_FILE_PATH}." >&2
        exit 1
    fi
done
if [ -z "${LABEL_FILE_PATHS// /}" ]; then
    echo "ERROR: LABEL_FILE_PATHS is empty (no silver files in ${DATA_DIRECTORY_PATH}/silver/${EVAL_NAME}?)." >&2
    exit 1
fi
if ! [[ "${EVAL_NAME}" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "ERROR: EVAL_NAME ${EVAL_NAME} may only contain letters, digits, '_' and '-' (job name)." >&2
    exit 1
fi
if [[ " ${METATOKEN_MODES} " == *" keep "* ]]; then
    echo "ERROR: METATOKEN_MODES ${METATOKEN_MODES}: keeping the metatoken on held-out data would use batch slots" \
         "borrowed from the corpus (evaluate_ablation_run.py refuses it); use drop." >&2
    exit 1
fi
if [ "${EVAL_ARTIFACT_FOLDER_PATH%/}" = "${ARTIFACT_FOLDER_PATH%/}/eval" ]; then
    echo "ERROR: EVAL_ARTIFACT_FOLDER_PATH must not be the manifest's eval folder (${ARTIFACT_FOLDER_PATH}/eval)." >&2
    exit 1
fi
JOB_NAME="${EXPERIMENT_TAG}_eval_${EVAL_NAME}"
CAMPAIGN_ENV_FILE_PATH="${ARTIFACT_FOLDER_PATH}/campaign.env"
MANIFEST_FILE_PATH="${ARTIFACT_FOLDER_PATH}/manifest.tsv"
for FILE_PATH in "${CAMPAIGN_ENV_FILE_PATH}" "${MANIFEST_FILE_PATH}"; do
    if [ ! -f "${FILE_PATH}" ]; then
        echo "ERROR: ${FILE_PATH} does not exist; run generate_corpus_ablation_runs.py first." >&2
        exit 1
    fi
done

# The configs must come from the current plan, base config and corpus config, for this campaign and code (the
# mini-corpus rows' evaluation data follow from the plan)
CURRENT_TAG="${EXPERIMENT_TAG}" CURRENT_CODE_PATH="${CODE_PATH}"
(
    source "${CAMPAIGN_ENV_FILE_PATH}"
    status=0
    for PAIR in "PLAN_MD5:${PLAN_FILE_PATH}" "BASE_CONFIG_MD5:${BASE_CONFIG_FILE_PATH}" \
                "CORPUS_CONFIG_MD5:${CORPUS_CONFIG_FILE_PATH}"; do
        KEY="${PAIR%%:*}" FILE="${PAIR#*:}"
        if [ "$(md5sum "${FILE}" | cut -d' ' -f1)" != "${!KEY}" ]; then
            echo "ERROR: ${FILE} changed since the configs were generated (${KEY}); rerun generate_corpus_ablation_runs.py." >&2
            status=1
        fi
    done
    if [ "${EXPERIMENT_TAG}" != "${CURRENT_TAG}" ] || [ "${CODE_PATH}" != "${CURRENT_CODE_PATH}" ]; then
        echo "ERROR: ${CAMPAIGN_ENV_FILE_PATH} is for tag ${EXPERIMENT_TAG} / code ${CODE_PATH}, the env file for" \
             "${CURRENT_TAG} / ${CURRENT_CODE_PATH}." >&2
        status=1
    fi
    if [ "$(cat "${CODE_PATH}/CODE_VERSION" 2>/dev/null)" != "${CODE_VERSION}" ]; then
        echo "ERROR: ${CODE_PATH}/CODE_VERSION differs from the configs' ${CODE_VERSION} (run setup_code.sh)." >&2
        status=1
    fi
    exit "${status}"
)

# Rows pending, running, suspended or in an unknown state in any evaluation array of this campaign and data: elements
# named <tag>_eval_<EVAL_NAME>[<row>] (job name and state; the training arrays, <tag>_train, do not match). bjobs exits
# non-zero when no job matches; any other failure (e.g. LSF not reachable) stops here, since rows that are queued
# already would otherwise be submitted a second time into the same evaluation folder.
BJOBS_STATUS=0
BJOBS_OUTPUT=$(bjobs -J "${JOB_NAME}*" -o "job_name stat" -noheader 2>&1) || BJOBS_STATUS=$?
if [ "${BJOBS_STATUS}" -ne 0 ] && ! printf '%s\n' "${BJOBS_OUTPUT}" | grep -q -i -E "is not found|no unfinished job"; then
    echo "ERROR: bjobs failed (exit code ${BJOBS_STATUS}), so the queued rows are unknown: ${BJOBS_OUTPUT}" >&2
    exit 1
fi
QUEUED_ROWS=$(printf '%s\n' "${BJOBS_OUTPUT}" \
    | awk -v name="${JOB_NAME}" '$2 ~ /^(PEND|PROV|WAIT|RUN|PSUSP|USUSP|SSUSP|UNKWN|ZOMBI)$/ && match($1, /\[[0-9]+\]$/) \
          && substr($1, 1, RSTART - 1) == name { print substr($1, RSTART + 1, RLENGTH - 2) }' \
    | sort -n -u | paste -s -d, -)

# Rows to submit: trained, not evaluated (unless RECHECK / FORCE_EVAL), not queued and with evaluation data
INCLUDE_EVALUATED=0
if [ "${RECHECK:-0}" = "1" ] || [ "${FORCE_EVAL:-0}" = "1" ]; then
    INCLUDE_EVALUATED=1
fi
INDICES=$(INCLUDE_EVALUATED="${INCLUDE_EVALUATED}" "${ENV_PATH}/bin/python" - "${MANIFEST_FILE_PATH}" "${ROWS}" \
    "${QUEUED_ROWS}" "${PLAN_FILE_PATH}" "${DATA_DIRECTORY_PATH}" "${EVAL_NAME}" "${EVAL_CORPUS_DATASET_PATH}" \
    "${EVAL_ARTIFACT_FOLDER_PATH}" "${LABEL_FILE_PATHS}" <<'PY'
import csv
import os
import sys
from pathlib import Path

from corpus_ablation_utils import eval_dataset_paths, eval_dataset_problem

(manifest_file_path, rows_spec, queued_spec, plan_file_path, data_directory_path, eval_name, corpus_eval_dataset_path,
 eval_artifact_folder_path, label_file_paths) = sys.argv[1:]
include_evaluated = os.environ.get("INCLUDE_EVALUATED") == "1"
rows = list(csv.DictReader(open(manifest_file_path), delimiter="\t"))
categories = sorted({row["category"] for row in rows})
names = set(categories) | {row["variant"] for row in rows}
wanted = None
if rows_spec:
    # Row numbers and ranges, or names: an ablation category (all its variants and replicates) or a variant
    wanted = set()
    for part in (part.strip() for part in rows_spec.split(",")):
        first, _, last = part.partition("-")
        if first.isdigit() and (last.isdigit() or not last):
            wanted.update(range(int(first), int(last or first) + 1))
        elif part in names:
            wanted.update(int(row["index"]) for row in rows if part in (row["category"], row["variant"]))
        else:
            sys.exit(f"ERROR: {part!r} is neither a row range nor a category or variant of the manifest. Categories: "
                     f"{', '.join(categories)}.")
queued = {int(index) for index in queued_spec.split(",") if index}
dataset_paths = eval_dataset_paths(rows, plan_file_path, data_directory_path, eval_name, corpus_eval_dataset_path)
states = ["not trained", "queued or running", "evaluated", "waiting for eval data", "to evaluate", "to re-check"]
selected, counts, table, waiting = [], dict.fromkeys(states, 0), [], {}
for row in rows:
    index = int(row["index"])
    if wanted is not None and index not in wanted:
        continue
    evaluated = (Path(eval_artifact_folder_path) / row["variant"] / row["run_id"] / "evaluation_complete").exists()
    problem = None
    if not (Path(row["run_folder_path"]) / "training_complete").exists():
        state = "not trained"
    elif index in queued:
        state = "queued or running"
    elif evaluated and not include_evaluated:
        state = "evaluated"
    elif (problem := eval_dataset_problem(dataset_paths[index], row["source"], label_file_paths.split())) is not None:
        state = "waiting for eval data"
        waiting[str(dataset_paths[index])] = problem
    else:
        state = "to re-check" if evaluated else "to evaluate"
    counts[state] += 1
    table.append((index, row["category"], row["variant"], row["replicate"], row["source"], state))
    if state in ("to evaluate", "to re-check"):
        selected.append(index)
if os.environ.get("DRY_RUN") == "1":
    print(f"{'row':>4}  {'category':<34} {'variant':<46} rep  {'source':<10} state", file=sys.stderr)
    for line in table:
        print(f"{line[0]:>4}  {line[1]:<34} {line[2]:<46} {line[3]:>3}  {line[4]:<10} {line[5]}", file=sys.stderr)
print(", ".join(f"{key}: {value}" for key, value in counts.items() if value or key != "to re-check"), file=sys.stderr)
for dataset_path in sorted(waiting):
    print(f"Waiting for the evaluation data {dataset_path}: {waiting[dataset_path]}.", file=sys.stderr)
ranges, start = [], None
for i, index in enumerate(selected):
    if start is None:
        start = index
    if i + 1 == len(selected) or selected[i + 1] != index + 1:
        ranges.append(str(start) if start == index else f"{start}-{index}")
        start = None
print(",".join(ranges))
PY
)
if [ -z "${INDICES}" ]; then
    echo "Nothing to submit."
    exit 0
fi

mkdir -p "${EVAL_ARTIFACT_FOLDER_PATH}/logs"
GPU_REQUEST="num=1${GPU_MODEL:+:gmodel=${GPU_MODEL}}:gmem=${EVAL_GPU_MEMORY}:mode=exclusive_process:block=yes"
COMMAND=(bsub -J "${JOB_NAME}[${INDICES}]%${MAX_CONCURRENT}" -q "${QUEUE}" -G "${LSF_GROUP}"
         -n "${EVAL_CORES}" -M "${EVAL_MEMORY}" -R "select[mem>${EVAL_MEMORY}] rusage[mem=${EVAL_MEMORY}] span[hosts=1]"
         -gpu "${GPU_REQUEST}"
         -o "${EVAL_ARTIFACT_FOLDER_PATH}/logs/eval_%J_%I.out" -e "${EVAL_ARTIFACT_FOLDER_PATH}/logs/eval_%J_%I.err"
         -env "all,EVAL_ENV_FILE_PATH=${EVAL_ENV_FILE_PATH},ENV_PATH=${ENV_PATH},EVAL_FP32=${EVAL_FP32:-0},FORCE_EVAL=${FORCE_EVAL:-0}")
if [ -n "${RUN_LIMIT:-}" ]; then
    COMMAND+=(-W "${RUN_LIMIT}")
fi
if [ -n "${RESERVATION:-}" ]; then
    COMMAND+=(-U "${RESERVATION}")
fi
echo "Rows: ${INDICES} (at most ${MAX_CONCURRENT} at a time, one GPU each; ${QUEUE}, group ${LSF_GROUP}; job ${JOB_NAME})"
if [ "${DRY_RUN:-0}" = "1" ]; then
    printf 'DRY_RUN:'
    printf ' %q' "${COMMAND[@]}"
    printf ' < evaluate_corpus_ablation_array.lsf\n'
    exit 0
fi
"${COMMAND[@]}" < evaluate_corpus_ablation_array.lsf
