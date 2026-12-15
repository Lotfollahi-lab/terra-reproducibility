"""Figures for niche identification at a fixed range of Leiden resolutions (score_fixed_resolutions.py).

Reads ``<method>/<dataset>_<method>_fixed_resolution_scores.csv`` for the main-figure datasets except the ISS
reproductive tract and writes to
``<FINAL_OUTPUT_FOLDER_PATH>/summary/``:
- ``fixed_resolution.csv``: every run (method, dataset, resolution, number of clusters, NMI, ARI);
- ``extra_figures/fixed_resolution/niche_{NMI,ARI}_fixed_resolution.{svg,pdf,png}``: paper-style bars as
  niche_{NMI,ARI}_comparison_human (bar = mean over the fixed resolutions, error bar = 1 SD, dots = resolutions);
- ``extra_figures/fixed_resolution/{NMI,ARI,n_clusters}_vs_resolution.{svg,png}``: one line per model (no TERRA variants, no HEIST) and
  dataset; the
  dashed line in the cluster-number panels is the ground-truth niche number.

Usage (terra environment):
    python plot_fixed_resolutions.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

sys.path.append(str(Path(__file__).parent))
import plot_results as P  # noqa: E402
from bench_utils import ALL_DATASETS, MULTI_SECTION_DATASETS, DATASET_LABELS, FINAL_OUTPUT_FOLDER_PATH, METHODS  # noqa: E402
import nature_style  # noqa: E402
from plot_summary import PAPER_EXCLUDE  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
# Main-figure datasets of score_fixed_resolutions.py without the ISS reproductive tract (left out here)
DATASETS = ALL_DATASETS   # every registered dataset with results
OUT = RESULTS / 'summary' / 'extra_figures' / 'fixed_resolution'
# Clustered with Leiden here, not k-means
P.METHODS['cell_type_composition_kmeans'] = dict(P.METHODS['cell_type_composition_kmeans'],
                                                 label='Neigh. Cell-Type Comp.')


def collect():
    frames = [pd.read_csv(path) for m in METHODS for d in DATASETS
              for path in [RESULTS / m / f'{d}_{m}_fixed_resolution_scores.csv'] if path.exists()]
    return pd.concat(frames, ignore_index=True)


def curves(df, metric, methods, labels, path):
    """One small panel per dataset (5 per row, 183 mm wide), one line per method; legend on the left."""
    import textwrap
    mm = 1 / 25.4
    n_cols = 5
    n_rows = -(-len(labels) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(183 * mm, 36 * mm * n_rows), sharey=metric != 'n_niches',
                             squeeze=False)
    for ax, (dataset, label) in zip(axes.flat, labels.items()):
        sub = df[df['dataset'] == dataset]
        for m in methods:
            run = sub[sub['method'] == m].sort_values('leiden_resolution')
            if run.empty:
                continue
            is_terra = m == 'terra'
            ax.plot(run['leiden_resolution'], run[metric], marker='o', markersize=1.5,
                    linewidth=1.2 if is_terra else 0.6, color=METHODS[m]['color'],
                    label=P.METHODS[m]['label'], zorder=3 if is_terra else 2)
        if metric == 'n_niches' and len(sub):
            ax.axhline(sub['n_target'].iloc[0], color='0.4', linestyle='--', linewidth=0.5)
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))   # plain text
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(textwrap.fill(label, 26), fontsize=6, pad=2)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(which='both', labelsize=5, length=2, width=0.4, pad=1)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_linewidth(0.4)
    for ax in list(axes.flat)[len(labels):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Leiden resolution', fontsize=6, labelpad=1)
    for row in axes:
        row[0].set_ylabel({'n_niches': 'Number of clusters'}.get(metric, metric), fontsize=6, labelpad=1)
    handles = {}
    for ax in axes.flat:   # legend over all panels (a method may be missing from the first one)
        for h, n in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(n, h)
    order = [P.METHODS[m]['label'] for m in methods if P.METHODS[m]['label'] in handles]
    left = 0.135 if max(map(len, order)) <= 22 else 0.2   # room for the legend on the left
    fig.legend([handles[n] for n in order], order, loc='center left', bbox_to_anchor=(0.0, 0.5), ncol=1,
               frameon=False, fontsize=5, handlelength=1.5)
    if metric == 'n_niches':
        fig.text(0.5 + left / 2, -0.02, 'Dashed line: number of annotated niches (log scale).', ha='center',
                 fontsize=5)
    fig.tight_layout(h_pad=0.8, w_pad=0.5, rect=(left, 0.02, 1, 1))
    nature_style.finalize(fig)
    for ext in ['svg', 'png']:
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(RESULTS / 'summary' / 'fixed_resolution.csv', index=False)
    labels = {d: DATASET_LABELS[d] for d in DATASETS}
    methods = [m for m in METHODS if m in set(df['method'])]
    summary = (df.groupby(['method', 'dataset'])[['NMI', 'ARI']].mean().unstack('dataset')
               .reindex(methods).round(3))
    summary[('NMI', 'mean')] = df.groupby('method')['NMI'].mean().reindex(methods).round(3)
    summary[('ARI', 'mean')] = df.groupby('method')['ARI'].mean().reindex(methods).round(3)
    print(summary.to_string())

    with plt.rc_context(P.PAPER_RC):
        for metric in ['NMI', 'ARI']:
            fig = P.plot_paper_metric_comparison(df, metric, labels, method_order=methods,
                                                 figsize_per_panel=(0.24 * len(methods) + 0.6, 2.6))
            for ext in ['svg', 'pdf', 'png']:
                nature_style.finalize(fig)
                fig.savefig(OUT / f'niche_{metric}_fixed_resolution.{ext}')
            plt.close(fig)
    # Curves: the model comparison without the TERRA variants and HEIST (plot_summary.PAPER_EXCLUDE)
    models = [m for m in P.split_methods(methods)['_models'] if m not in PAPER_EXCLUDE]
    curve_labels = {d: lab for d, lab in labels.items() if d in set(df['dataset'])}
    for metric in ['NMI', 'ARI', 'n_niches']:
        curves(df, metric, models, curve_labels, OUT / f'{"n_clusters" if metric == "n_niches" else metric}_vs_resolution')
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
