#!/bin/bash
#
# Niche label transfer benchmark with the non-foundation-model baselines added (neigh-expr-pca,
# cell-type-composition, banksy, cellcharter, nichecompass), in two settings:
#   knn -- zero-shot kNN on frozen embeddings, k selected on the inner fold (zeroshot-transfer_outer-fold.py and
#          compute_extra_metrics_outer-fold.py, as zeroshot.sh)
#   lp  -- linear probing with one identical setup for every model (linear-probing_outer-fold.py with
#          config/finetuning/linear-probing-all_xhs_niche-transfer.yaml: z-scored features, seeded)
# plus the embedding step of the GPU baselines:
#   embed -- CellCharter / NicheCompass embeddings of all cells (analysis/inference/compute_baseline_embeddings.py),
#            sliced into the niche-transfer folds (analysis/finetune/transfer_embeddings_between_splits.py)
#
# Usage (from the repository root; outer fold from the last argument or LSB_JOBINDEX):
#   config/finetuning/baselines.sh embed MODEL
#   config/finetuning/baselines.sh knn MODEL CONFIG_FILE [OUTER_FOLD]
#   config/finetuning/baselines.sh lp MODEL CONFIG_FILE [OUTER_FOLD]

set -euo pipefail

STEP=$1
MODEL_NAME=$2
CONFIG_FILE=${3:-}
OUTER_FOLD=${4:-${LSB_JOBINDEX:-}}

PYTHON_TERRA=/nfs/team361/sb75/.venvs/terra/bin/python                       # terra (knn/linear classifier), torch
PYTHON_CELLCHARTER=/nfs/team361/sb75/.venvs/cellcharter/bin/python
PYTHON_NICHECOMPASS=/nfs/team361/sb75/.venvs/nichecompass/bin/python

echo "Step ${STEP} | model ${MODEL_NAME} | outer fold ${OUTER_FOLD:-n/a} | config ${CONFIG_FILE:-n/a} | host $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv || echo "No GPU"

case "${STEP}" in
    embed)
        case "${MODEL_NAME}" in
            cellcharter)  PYTHON=${PYTHON_CELLCHARTER} ;;
            nichecompass) PYTHON=${PYTHON_NICHECOMPASS} ;;
            *) echo "Error: embed is for cellcharter or nichecompass (the others run on CPU)" >&2; exit 1 ;;
        esac
        export NUMBA_CPU_NAME=generic
        # EMBED_ARGS: extra arguments, e.g. EMBED_ARGS="--n_epochs 40" (NicheCompass)
        "${PYTHON}" -u analysis/inference/compute_baseline_embeddings.py --method "${MODEL_NAME}" ${EMBED_ARGS:-}
        # Slice into the niche-transfer folds
        "${PYTHON_TERRA}" analysis/finetune/transfer_embeddings_between_splits.py --models "${MODEL_NAME}" \
            --source-adata /nfs/team361/am84/TERRA/data/xhs/xhs_harmonized_nemo_heldout.h5ad \
            --source-embeddings "/nfs/team361/me13/TERRA/data/xhs/${MODEL_NAME}_emb.npy" \
            --source-label-column niche19 --target-dir /nfs/team361/me13/TERRA/tasks/xhs_niche-transfer
        ;;
    knn)
        TASK_DIR=$(grep '^task_dir:' "${CONFIG_FILE}" | awk '{print $2}')
        "${PYTHON_TERRA}" analysis/finetune/zeroshot-transfer_outer-fold.py \
            --config "${CONFIG_FILE}" --model "${MODEL_NAME}" --outer-fold "${OUTER_FOLD}"
        # Macro-F1 and AUC-ROC of the selected k (as for the foundation models)
        "${PYTHON_TERRA}" analysis/finetune/compute_extra_metrics_outer-fold.py \
            --task-dir "${TASK_DIR}" --model "${MODEL_NAME}" --outer-fold "${OUTER_FOLD}" --knn-batch-size 2000
        ;;
    lp)
        "${PYTHON_TERRA}" analysis/finetune/linear-probing_outer-fold.py \
            --config "${CONFIG_FILE}" --model "${MODEL_NAME}" --outer-fold "${OUTER_FOLD}"
        ;;
    *)
        echo "Error: STEP must be embed, knn or lp" >&2
        exit 1
        ;;
esac
