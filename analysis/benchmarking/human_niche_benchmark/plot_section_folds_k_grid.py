"""Figures of the common cluster numbers on held-out section folds (score_section_folds_k_grid.py).

Reads ``section_folds_k_grid/<method>/<dataset>_<method>_section_folds_k_grid.csv`` and writes to
``<FINAL_OUTPUT_FOLDER_PATH>/summary/``:
- ``section_folds_k_grid.csv``: one row per method, dataset and fold (NMI/ARI averaged over the k-grid; number of
  k values not reached exactly);
- ``extra_figures/section_folds_k_grid/niche_{NMI,ARI}_section_folds_k_grid{,_models,_ablation}.{svg,pdf,png}``:
  paper-style bars as niche_{NMI,ARI}_k_grid (bar = mean over the held-out folds, error bar = 1 SD, dots = folds,
  each the mean over k); ``_models`` = TERRA vs the other methods, ``_ablation`` = TERRA and its variants.

Usage (terra or banksy environment):
    python plot_section_folds_k_grid.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.append(str(Path(__file__).parent))
import plot_results as P  # noqa: E402
from bench_utils import ALL_DATASETS, MULTI_SECTION_DATASETS, DATASET_LABELS, FINAL_OUTPUT_FOLDER_PATH, METHODS  # noqa: E402
import nature_style  # noqa: E402

DATASETS = MULTI_SECTION_DATASETS   # as score_section_folds_k_grid
RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
OUT = RESULTS / 'summary' / 'extra_figures' / 'section_folds_k_grid'


def collect():
    frames = [pd.read_csv(path) for m in METHODS for d in DATASETS
              for path in [RESULTS / 'section_folds_k_grid' / m / f'{d}_{m}_section_folds_k_grid.csv']
              if path.exists()]
    runs = pd.concat(frames, ignore_index=True)
    keys = ['method', 'dataset', 'fold', 'held_out_sections', 'n_cells']
    folds = runs.groupby(keys)[['NMI', 'ARI']].mean()
    folds['n_k_not_reached'] = runs.groupby(keys)['matched'].apply(lambda s: int((~s.astype(bool)).sum()))
    return folds.reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = collect()
    folds.to_csv(RESULTS / 'summary' / 'section_folds_k_grid.csv', index=False)
    labels = {d: DATASET_LABELS[d] for d in DATASETS if d in set(folds['dataset'])}
    methods = [m for m in METHODS if m in set(folds['method'])]
    summary = folds.groupby(['method', 'dataset'])[['NMI', 'ARI']].mean().unstack('dataset').reindex(methods)
    print(summary.round(3).to_string())
    missed = folds[folds['n_k_not_reached'] > 0]
    if len(missed):
        print('Folds with k values not reached exactly (closest cluster number used):')
        print(missed[['method', 'dataset', 'fold', 'n_k_not_reached']].to_string(index=False))

    groups = {'': methods, **P.split_methods(methods)}
    with plt.rc_context(P.PAPER_RC):
        for group, group_methods in groups.items():
            for metric in ['NMI', 'ARI']:
                fig = P.plot_paper_metric_comparison(folds, metric, labels, group_methods,
                                                     P.split_figsize(len(group_methods)))
                for ext in ['svg', 'pdf', 'png']:
                    nature_style.finalize(fig)
                    fig.savefig(OUT / f'niche_{metric}_section_folds_k_grid{group}.{ext}')
                plt.close(fig)
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
