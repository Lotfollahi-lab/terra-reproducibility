"""Figures for niche identification at a common grid of cluster numbers (score_k_grid.py).

Reads ``<method>/<dataset>_<method>_k_grid_scores.csv`` and writes to ``<FINAL_OUTPUT_FOLDER_PATH>/summary/``:
- ``k_grid.csv``: one row per method, dataset and k (selected resolution, cluster number, NMI, ARI, matched);
- ``extra_figures/k_grid/niche_{NMI,ARI}_k_grid.{svg,pdf,png}``: paper-style bars as niche_{NMI,ARI}_comparison_human
  (bar = mean over the k-grid, error bar = 1 SD, dots = k values; hollow dots = k not reached exactly, closest
  cluster number used);
- ``extra_figures/k_grid/niche_{NMI,ARI}_k_grid_{models,ablation}.*``: the same bars split into TERRA vs the other methods
  and TERRA and its variants (plot_results.ABLATION);
- ``extra_figures/k_grid/{NMI,ARI}_vs_k.{svg,png}``: one line per model (no TERRA variants, no HEIST) and dataset; dashed line = ground-truth niche
  number; ``{NMI,ARI}_vs_k_{models,ablation}.*``: the same split as the bars.

Usage (terra environment):
    python plot_k_grid.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_results as P  # noqa: E402
from bench_utils import ALL_DATASETS, MULTI_SECTION_DATASETS, DATASET_LABELS, FINAL_OUTPUT_FOLDER_PATH, METHODS  # noqa: E402
import nature_style  # noqa: E402
from plot_summary import PAPER_EXCLUDE  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
OUT = RESULTS / 'summary' / 'extra_figures' / 'k_grid'
DATASETS = ALL_DATASETS   # every registered dataset with results
LABELS = DATASET_LABELS


def collect():
    frames = [pd.read_csv(path) for m in METHODS for d in DATASETS
              for path in [RESULTS / m / f'{d}_{m}_k_grid_scores.csv'] if path.exists()]
    return pd.concat(frames, ignore_index=True)


def mark_unmatched(fig, df, metric, labels, methods):
    """Hollow white dots over the k values that were not reached exactly."""
    for ax, dataset in zip(fig.axes, labels):
        sub = df[(df['dataset'] == dataset) & ~df['matched']]
        for _, row in sub.iterrows():
            ax.scatter(methods.index(row['method']), row[metric], s=12, facecolor='white', edgecolor='0.15',
                       linewidth=0.6, zorder=5)


def curves(df, metric, methods, labels, path):
    """One small panel per dataset (5 per row, 183 mm wide), one line per method; legend on the left."""
    import textwrap
    mm = 1 / 25.4
    n_cols = 5
    n_rows = int(np.ceil(len(labels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(183 * mm, 36 * mm * n_rows), sharey=True, squeeze=False)
    for ax, (dataset, label) in zip(axes.flat, labels.items()):
        sub = df[df['dataset'] == dataset]
        for m in methods:
            run = sub[sub['method'] == m].sort_values('k')
            if run.empty:
                continue
            is_terra = m == 'terra'
            ax.plot(run['k'], run[metric], marker='o', markersize=1.5, linewidth=1.2 if is_terra else 0.6,
                    color=METHODS[m]['color'], label=METHODS[m]['label'], zorder=3 if is_terra else 2)
        if len(sub):
            ax.axvline(sub['n_target'].iloc[0], color='0.4', linestyle='--', linewidth=0.5)
        ax.set_title(textwrap.fill(label, 26), fontsize=6, pad=2)
        ax.set_xticks([3, 5, 10, 15, 20])
        ax.tick_params(labelsize=5, length=2, width=0.4, pad=1)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_linewidth(0.4)
    for ax in list(axes.flat)[len(labels):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Number of clusters (k)', fontsize=6, labelpad=1)
    for row in axes:
        row[0].set_ylabel(metric, fontsize=6, labelpad=1)
    handles, names = {}, {}
    for ax in axes.flat:   # legend over all panels (a method may be missing from the first one)
        for h, n in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(n, h)
    order = [METHODS[m]['label'] for m in methods if METHODS[m]['label'] in handles]
    left = 0.135 if max(map(len, order)) <= 20 else 0.2   # room for the legend on the left
    fig.legend([handles[n] for n in order], order, loc='center left', bbox_to_anchor=(0.0, 0.5), ncol=1,
               frameon=False, fontsize=5, handlelength=1.5)
    fig.text(0.5 + left / 2, -0.02, 'Dashed line: number of annotated niches.', ha='center', fontsize=5)
    fig.tight_layout(h_pad=0.8, w_pad=0.5, rect=(left, 0.02, 1, 1))
    nature_style.finalize(fig)
    for ext in ['svg', 'png']:
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(RESULTS / 'summary' / 'k_grid.csv', index=False)
    labels = {d: LABELS[d] for d in DATASETS if d in set(df['dataset'])}
    methods = [m for m in METHODS if m in set(df['method'])]
    summary = df.groupby(['method', 'dataset'])[['NMI', 'ARI']].mean().unstack('dataset').reindex(methods)
    summary[('NMI', 'mean')] = df.groupby('method')['NMI'].mean().reindex(methods)
    summary[('ARI', 'mean')] = df.groupby('method')['ARI'].mean().reindex(methods)
    print(summary.round(3).to_string())
    unmatched = df[~df['matched']]
    if len(unmatched):
        print('k not reached exactly (closest cluster number used):')
        print(unmatched[['method', 'dataset', 'k', 'n_niches']].to_string(index=False))

    with plt.rc_context(P.PAPER_RC):
        for metric in ['NMI', 'ARI']:
            fig = P.plot_paper_metric_comparison(df, metric, labels, method_order=methods,
                                                 figsize_per_panel=(0.24 * len(methods) + 0.6, 2.6))
            mark_unmatched(fig, df, metric, list(labels), methods)
            for ext in ['svg', 'pdf', 'png']:
                nature_style.finalize(fig)
                fig.savefig(OUT / f'niche_{metric}_k_grid.{ext}')
            plt.close(fig)
        for group, group_methods in P.split_methods(methods).items():
            for metric in ['NMI', 'ARI']:
                fig = P.plot_paper_metric_comparison(df, metric, labels, method_order=group_methods,
                                                     figsize_per_panel=P.split_figsize(len(group_methods)))
                mark_unmatched(fig, df[df['method'].isin(group_methods)], metric, list(labels), group_methods)
                for ext in ['svg', 'pdf', 'png']:
                    nature_style.finalize(fig)
                    fig.savefig(OUT / f'niche_{metric}_k_grid{group}.{ext}')
                plt.close(fig)
    for metric in ['NMI', 'ARI']:
        # Main curves: the model comparison without HEIST (plot_summary.PAPER_EXCLUDE), as in the paper heatmap
        models = [m for m in P.split_methods(methods)['_models'] if m not in PAPER_EXCLUDE]
        curves(df, metric, models, labels, OUT / f'{metric}_vs_k')
        for group, group_methods in P.split_methods(methods).items():
            curves(df, metric, group_methods, labels, OUT / f'{metric}_vs_k{group}')
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
