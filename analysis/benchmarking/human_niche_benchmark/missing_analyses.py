"""List the (method, dataset) pairs whose analysis output is missing, one 'method dataset' per line.

    python missing_analyses.py k_grid | fixed_resolutions | section_folds | section_folds_k_grid

Used by submit_missing_analyses.sh to submit one job per missing pair (no array indices, so pairs finishing while
others are queued cannot shift what an array element runs). Pairs come from each analysis' own pairs().
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from bench_utils import FINAL_OUTPUT_FOLDER_PATH  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
OUTPUTS = {
    'k_grid': ('score_k_grid', lambda m, d: RESULTS / m / f'{d}_{m}_k_grid_scores.csv'),
    'fixed_resolutions': ('score_fixed_resolutions', lambda m, d: RESULTS / m / f'{d}_{m}_fixed_resolution_scores.csv'),
    'section_folds': ('score_section_folds',
                      lambda m, d: RESULTS / 'section_folds' / m / f'{d}_{m}_section_folds.csv'),
    'section_folds_k_grid': ('score_section_folds_k_grid',
                             lambda m, d: RESULTS / 'section_folds_k_grid' / m / f'{d}_{m}_section_folds_k_grid.csv'),
}

if __name__ == '__main__':
    module, output = OUTPUTS[sys.argv[1]]
    for m, d in __import__(module).pairs():
        if not output(m, d).exists():
            print(m, d)
