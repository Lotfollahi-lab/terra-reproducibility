"""Figures of the leave-one-section-out niche identification (score_section_folds.py).

Reads ``section_folds/<method>/<dataset>_<method>_section_folds.csv`` and writes to
``<FINAL_OUTPUT_FOLDER_PATH>/summary/``:
- ``section_folds.csv``: one row per method, dataset and held-out section (mean NMI/ARI over the section's sweep,
  headline NMI/ARI, cluster number and target);
- ``extra_figures/section_folds/niche_{NMI,ARI}_section_folds{,_models,_ablation}.{svg,pdf,png}``: paper-style bars as
  niche_{NMI,ARI}_comparison_human (bar = mean over the held-out sections, error bar = 1 SD, dots = held-out
  sections); ``_models`` = TERRA vs the other methods, ``_ablation`` = TERRA and its variants.

Usage (terra or banksy environment):
    python plot_section_folds.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.append(str(Path(__file__).parent))
import plot_results as P  # noqa: E402
from bench_utils import DATASET_LABELS, FINAL_OUTPUT_FOLDER_PATH, METHODS  # noqa: E402
from score_section_folds import DATASETS, MIN_FOLD_TARGET  # noqa: E402
import nature_style  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
OUT = RESULTS / 'summary' / 'extra_figures' / 'section_folds'


def collect():
    frames = [pd.read_csv(path) for m in METHODS for d in DATASETS
              for path in [RESULTS / 'section_folds' / m / f'{d}_{m}_section_folds.csv'] if path.exists()]
    runs = pd.concat(frames, ignore_index=True)
    keys = ['method', 'dataset', 'fold', 'held_out_section']
    sweep = runs[runs['in_sweep']].groupby(keys)[['NMI', 'ARI']].mean()
    head = runs[runs['headline']].set_index(keys)[['NMI', 'ARI', 'n_niches', 'n_target', 'n_cells']]
    folds = sweep.join(head.add_prefix('headline_')).reset_index()
    return folds[folds['headline_n_target'] >= MIN_FOLD_TARGET]   # older outputs still hold such folds


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = collect()
    folds.to_csv(RESULTS / 'summary' / 'section_folds.csv', index=False)
    labels = {d: DATASET_LABELS[d] for d in DATASETS if d in set(folds['dataset'])}
    methods = [m for m in METHODS if m in set(folds['method'])]
    summary = folds.groupby(['method', 'dataset'])[['NMI', 'ARI']].mean().unstack('dataset').reindex(methods)
    print(summary.round(3).to_string())
    missed = folds[folds['headline_n_niches'] != folds['headline_n_target']]
    if len(missed):
        print('Target not reached in held-out section (closest cluster number used):')
        print(missed[['method', 'dataset', 'held_out_section', 'headline_n_niches', 'headline_n_target']]
              .to_string(index=False))

    groups = {'': methods, **P.split_methods(methods)}
    with plt.rc_context(P.PAPER_RC):
        for group, group_methods in groups.items():
            for metric in ['NMI', 'ARI']:
                fig = P.plot_paper_metric_comparison(folds, metric, labels, group_methods,
                                                     P.split_figsize(len(group_methods)))
                for ext in ['svg', 'pdf', 'png']:
                    nature_style.finalize(fig)
                    fig.savefig(OUT / f'niche_{metric}_section_folds{group}.{ext}')
                plt.close(fig)
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
