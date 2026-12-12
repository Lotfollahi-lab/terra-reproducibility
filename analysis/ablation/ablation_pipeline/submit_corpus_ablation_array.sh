#!/bin/bash
# Submit the training job array of the corpus ablation campaign (run_corpus_ablation_array.lsf): one element per
# manifest row that is not trained yet (no training_complete in its run folder), not pending or running in an array
# of the campaign already (elements <tag>_train[<row>] in bjobs), and whose data exist (corpus rows once the subset
# split exists, mini-corpus rows once their tokenized dataset and index split exist), at most MAX_CONCURRENT at a time
# (default 8), each on one GPU of training-parallel (group s10396). Refuses if the configs were generated from another
# plan, base config or corpus config, or for another pinned code version (regenerate with
# generate_corpus_ablation_runs.py). Rows can thus be submitted while another array of the campaign runs (e.g. the
# mini-corpus rows, or failed rows again); each array has its own MAX_CONCURRENT, so to keep 8 GPUs in all, lower the
# running array's limit first (bmod -J "%4" <job id>) and submit the new rows with MAX_CONCURRENT=4.
#
# Usage: bash submit_corpus_ablation_array.sh ENV_FILE [ROWS]
#   ROWS: manifest indices, e.g. "1-67" or "1,4,9-12", and/or names of ablation categories (every variant and
#   replicate of the category, e.g. "base,masking_ratio") or variants (e.g. "08_mask"), comma-separated (default: all);
#   of these, only rows that need training, are not queued and whose data exist are submitted. DRY_RUN=1 lists them.
# Options (environment, or the env file): MAX_CONCURRENT (8), RUN_LIMIT (bsub -W [hours:]minutes; empty: the queue's
#   limit, 7 days on training-parallel), RESERVATION (bsub -U, e.g. lotfollahi-training-parallel), GPU_MODEL (e.g.
#   NVIDIAH200, as lshosts -gpu -w prints it; empty: any GPU with 80 GB), DRY_RUN=1 (print the bsub command only).

set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [ ! -f "$1" ]; then
    echo "Usage: bash submit_corpus_ablation_array.sh ENV_FILE [ROWS]  (ENV_FILE: e.g. datasets/corpus_sub0p1pct.env)" >&2
    exit 1
fi
# Launch options set on the command line take precedence over those of the env file
OPTION_NAMES="MAX_CONCURRENT RUN_LIMIT RESERVATION GPU_MODEL"
for NAME in ${OPTION_NAMES}; do
    if [ -n "${!NAME+x}" ]; then
        declare "COMMAND_LINE_${NAME}=${!NAME}"
    fi
done
source "$1"
for NAME in ${OPTION_NAMES}; do
    SAVED="COMMAND_LINE_${NAME}"
    if [ -n "${!SAVED+x}" ]; then
        declare "${NAME}=${!SAVED}"
    fi
done
ROWS="${2:-}"
cd "$(dirname "${BASH_SOURCE[0]}")"
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"
JOB_NAME="${EXPERIMENT_TAG}_train"
CAMPAIGN_ENV_FILE_PATH="${ARTIFACT_FOLDER_PATH}/campaign.env"
MANIFEST_FILE_PATH="${ARTIFACT_FOLDER_PATH}/manifest.tsv"
for FILE_PATH in "${CAMPAIGN_ENV_FILE_PATH}" "${MANIFEST_FILE_PATH}"; do
    if [ ! -f "${FILE_PATH}" ]; then
        echo "ERROR: ${FILE_PATH} does not exist; run generate_corpus_ablation_runs.py first." >&2
        exit 1
    fi
done

# The configs must come from the current plan, base config and corpus config, for this campaign and code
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

# Rows pending, running, suspended or in an unknown state in any array of the campaign: elements named
# <tag>_train[<row>] (ask bjobs for the job name and state; the columns of bjobs -w shift for pending jobs, which have no
# execution host). bjobs exits non-zero when no job matches; any other failure (e.g. LSF not reachable) stops here,
# since rows that run already would otherwise be submitted a second time into the same run folder.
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

# Rows to submit: not trained, not queued and with data
INDICES=$("${ENV_PATH}/bin/python" - "${MANIFEST_FILE_PATH}" "${ROWS}" "${QUEUED_ROWS}" <<'PY'
import csv
import os
import sys
from pathlib import Path

import yaml

manifest_file_path, rows_spec, queued_spec = sys.argv[1], sys.argv[2], sys.argv[3]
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
selected, counts, table = [], {"trained": 0, "queued or running": 0, "waiting for data": 0, "to submit": 0}, []
for row in rows:
    index = int(row["index"])
    if wanted is not None and index not in wanted:
        continue
    if (Path(row["run_folder_path"]) / "training_complete").exists():
        state = "trained"
    elif index in queued:
        state = "queued or running"
    else:
        data = yaml.safe_load(open(row["config_file_path"]))["data"]
        state = ("to submit" if all(Path(data[key]).exists() for key in ["tokenized_data_folder_path", "precomputed_split"])
                 else "waiting for data")
    counts[state] += 1
    table.append((index, row["category"], row["variant"], row["replicate"], row["source"], state))
    if state == "to submit":
        selected.append(index)
if os.environ.get("DRY_RUN") == "1":
    print(f"{'row':>4}  {'category':<34} {'variant':<46} rep  {'source':<10} state", file=sys.stderr)
    for line in table:
        print(f"{line[0]:>4}  {line[1]:<34} {line[2]:<46} {line[3]:>3}  {line[4]:<10} {line[5]}", file=sys.stderr)
print(", ".join(f"{key}: {value}" for key, value in counts.items()), file=sys.stderr)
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

mkdir -p "${ARTIFACT_FOLDER_PATH}/logs"
COMMAND=(bsub -J "${JOB_NAME}[${INDICES}]%${MAX_CONCURRENT}"
         -o "${ARTIFACT_FOLDER_PATH}/logs/train_%J_%I.out" -e "${ARTIFACT_FOLDER_PATH}/logs/train_%J_%I.err"
         -env "all,ARTIFACT_FOLDER_PATH=${ARTIFACT_FOLDER_PATH},ENV_PATH=${ENV_PATH}")
if [ -n "${RUN_LIMIT:-}" ]; then
    COMMAND+=(-W "${RUN_LIMIT}")
fi
if [ -n "${RESERVATION:-}" ]; then
    COMMAND+=(-U "${RESERVATION}")
fi
if [ -n "${GPU_MODEL:-}" ]; then
    COMMAND+=(-gpu "num=1:gmodel=${GPU_MODEL}:gmem=80000:mode=exclusive_process:block=yes")
fi
echo "Rows: ${INDICES} (at most ${MAX_CONCURRENT} at a time, one GPU each)"
if [ "${DRY_RUN:-0}" = "1" ]; then
    printf 'DRY_RUN:'
    printf ' %q' "${COMMAND[@]}"
    printf ' < run_corpus_ablation_array.lsf\n'
    exit 0
fi
"${COMMAND[@]}" < run_corpus_ablation_array.lsf
