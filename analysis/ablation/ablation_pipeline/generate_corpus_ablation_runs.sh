#!/bin/bash
# Run configs, manifest and campaign.env of a corpus ablation campaign (generate_corpus_ablation_runs.py) with every
# value of its env file, so that a regeneration cannot drop one (rows that are already trained or running keep their
# run ids only if their configs come out byte-identical). Extra arguments are passed on, e.g.
# --minicorpus_norm_factor_file_path after a factor fill of the mini-corpus (FARM_minicorpus.md, step 7).
#
# Usage: bash generate_corpus_ablation_runs.sh ENV_FILE [EXTRA ARGUMENTS]   (ENV_FILE: e.g. datasets/corpus_sub0p1pct.env)

set -euo pipefail

if [ "$#" -lt 1 ] || [ ! -f "$1" ]; then
    echo "Usage: bash generate_corpus_ablation_runs.sh ENV_FILE [EXTRA ARGUMENTS]" >&2
    exit 1
fi
source "$1"
shift
cd "$(dirname "${BASH_SOURCE[0]}")"
# The optimizer schedule is optional in the env file (unset: the base config's)
SCHEDULE_ARGUMENTS=()
for PAIR in "START_LR:--start_lr" "LR:--lr" "FINAL_LR:--final_lr"; do
    NAME="${PAIR%%:*}"
    if [ -n "${!NAME:-}" ]; then
        SCHEDULE_ARGUMENTS+=("${PAIR#*:}" "${!NAME}")
    fi
done
if [ -n "${EMA:-}" ]; then
    read -r -a EMA_VALUES <<< "${EMA}"
    SCHEDULE_ARGUMENTS+=(--ema "${EMA_VALUES[@]}")
fi
"${ENV_PATH}/bin/python" generate_corpus_ablation_runs.py --plan_file_path "${PLAN_FILE_PATH}" \
    --base_config_file_path "${BASE_CONFIG_FILE_PATH}" --corpus_config_file_path "${CORPUS_CONFIG_FILE_PATH}" \
    --data_directory_path "${DATA_DIRECTORY_PATH}" --subset_split_file_path "${SUBSET_SPLIT_FILE_PATH}" \
    --minicorpus_name "${MINICORPUS_NAME}" --token_dictionary_file_path "${TOKEN_DICTIONARY_FILE_PATH}" \
    --norm_factor_file_path "${NORM_FACTOR_FILE_PATH}" --artifact_folder_path "${ARTIFACT_FOLDER_PATH}" \
    --experiment_tag "${EXPERIMENT_TAG}" --epochs "${EPOCHS}" --warmup "${WARMUP}" --batch_size "${BATCH_SIZE}" \
    ${SCHEDULE_ARGUMENTS[@]+"${SCHEDULE_ARGUMENTS[@]}"} --num_workers "${NUM_WORKERS}" --n_special_values "${N_SPECIAL_VALUES}" \
    --code_path "${CODE_PATH}" "$@"
