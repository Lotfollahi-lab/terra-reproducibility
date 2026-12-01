#!/bin/bash
# Submit one farm CPU job per (method, dataset) pair whose analysis output is missing (missing_analyses.py), for the
# k-grid, fixed-resolution, section k-fold and section k-fold k-grid analyses. Re-run after new method results
# arrive; pairs already done or already queued under the same job name are skipped. From this folder:
#   bash submit_missing_analyses.sh [analysis ...]     # default: all four
set -uo pipefail
cd "$(dirname "$0")"
source config.sh
LOGS=../../../artifacts/benchmarking/human/logs
declare -A SCRIPT=([k_grid]=score_k_grid.py [fixed_resolutions]=score_fixed_resolutions.py
                   [section_folds]=score_section_folds.py [section_folds_k_grid]=score_section_folds_k_grid.py)
queued=$(bjobs -w 2>/dev/null | awk 'NR>1 {print $7}')
for analysis in "${@:-k_grid fixed_resolutions section_folds section_folds_k_grid}"; do
  for a in $analysis; do
    "$PYTHON_BANKSY" missing_analyses.py "$a" | while read -r method dataset; do
      name="${a}_${method}_${dataset}"
      grep -qx "$name" <<< "$queued" && { echo "queued: $name"; continue; }
      # Visium HD breast (1.5M bins), CAMEO breast (2.1M cells): more memory, long queue; CAMEO lung: 22 folds
      case "$dataset" in
        vhb3003-3b_1p|xhb3005-7b_1p) q=long; mem=256; wall=48:00 ;;
        xhl3001-22b_1p) q=long; mem=128; wall=48:00 ;;
        *) q=normal; mem=96; wall=12:00 ;;
      esac
      bsub -G team361 -q $q -J "$name" -n 10 -M ${mem}GB -R "select[mem>${mem}GB] rusage[mem=${mem}GB] span[hosts=1]" \
           -W $wall -o "$LOGS/${name}_%J.out" -e "$LOGS/${name}_%J.err" \
           "source config.sh; export OMP_NUM_THREADS=1; \"\$PYTHON_BANKSY\" ${SCRIPT[$a]} --method $method --dataset $dataset"
    done
  done
done
