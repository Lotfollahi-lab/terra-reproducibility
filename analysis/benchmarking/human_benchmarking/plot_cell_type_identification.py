"""
Cell-type identification figure (benchmarking_comparison.ipynb, section 4) with scVI added.

TERRA, CellPLM, Nicheformer and scGPT-spatial: the existing result tables in --results_dir (read only), as in the
notebook; scVI: scvi_cell_type_benchmarking.py output in --scvi_dir. Bars: mean over the 9 Leiden resolutions; dots:
the resolutions; style of the notebook's figure cell, with smaller fonts.

A second version (..._scvi_ssl) adds TERRA SSL fine-tuned (a16 recipe: self-supervised, no labels, on all cells of the
3 eczema sections) on Xenium eczema only, from the joint clustering of the 3 sections in score_cell_type_sections.py
(section 'all'; same 9-resolution protocol, cell_type_scoring.py). Its base resolution comes from that rescoring, so
it can differ slightly from the original tables (TERRA rescored that way: mean NMI 0.557; original table 0.563).

Usage (terra or banksy environment):
    python plot_cell_type_identification.py
"""

import argparse
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'human_niche_benchmark'))
import nature_style  # noqa: E402

TERRA_MODEL_TIMESTAMP = '01112025_081731_614'
DATASETS = [('xhs1000-39b_1p', 'Xenium\n Eczema'),
            ('chl59-8b_1p', 'NanoString\n CosMx\n NSCLC'),
            ('xhp1016-18b_1p', 'Xenium\n Developing\n Pancreas\n'),
            ('shp75-4b_1p', 'STARmap\n Healthy\n Placenta\n')]
# label, file name pattern ({d} = dataset), source folder ('results' or 'scvi')
METHODS = [('TERRA', '{d}_terra_metric_scores_cell_type_' + TERRA_MODEL_TIMESTAMP + '.csv', 'results'),
           ('CellPLM', '{d}_cellplm_metric_scores_cell_type.csv', 'results'),
           ('Nicheformer', '{d}_nicheformer_metric_scores_cell_type.csv', 'results'),
           ('scGPT-spatial', '{d}_scgpt-spatial_metric_scores_cell_type.csv', 'results'),
           ('scVI', '{d}_scvi_metric_scores_cell_type.csv', 'scvi')]
SSL_LABEL = 'TERRA SSL fine-tuned'
SSL_METHOD = 'TERRA SSL fine-tuned (a16 recipe), all 3 sections (cell)'   # score_cell_type_sections.py method name
SSL_DATASET = 'xhs1000-39b_1p'


def load(args, ssl=False):
    frames = []
    for method, pattern, source in METHODS:
        if ssl and method == 'CellPLM':   # fine-tuned TERRA right after TERRA
            scores = pd.read_csv(Path(args.sections_dir) / f'{SSL_DATASET}_cell_type_section_scores.csv')
            df = scores[(scores['section'] == 'all') & (scores['method'] == SSL_METHOD)]
            if len(df) != 9:
                raise ValueError(f'{SSL_METHOD}: {len(df)} joint runs, expected 9.')
            frames.append(df[['leiden_resolution', 'n_cell_types', 'NMI', 'ARI']].assign(
                dataset=dict(DATASETS)[SSL_DATASET], method=SSL_LABEL))
        folder = Path(args.results_dir if source == 'results' else args.scvi_dir)
        for dataset, label in DATASETS:
            path = folder / pattern.format(d=dataset)
            if not path.exists():
                print(f'Missing: {path}')
                continue
            df = pd.read_csv(path)
            df['dataset'] = label
            df['method'] = method
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def plot(df, metric, out_path):
    sns.set(style='white')
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    palette = 'Set2'
    sns.barplot(x='dataset', y=metric, hue='method', data=df, palette=palette, dodge=True, errorbar=None, width=0.8,
                edgecolor='black', linewidth=0.85, ax=ax)
    sns.stripplot(x='dataset', y=metric, hue='method', data=df, dodge=True, jitter=False, size=2.5, marker='o',
                  edgecolor='black', linewidth=0.45, alpha=0.75, palette=palette, ax=ax)

    handles, labels = ax.get_legend_handles_labels()
    by_label = OrderedDict(zip(labels, handles))
    if ax.legend_ is not None:
        ax.legend_.remove()
    methods = list(by_label.keys())
    colors = sns.color_palette(palette, len(methods))
    custom_handles = [Line2D([0], [0], marker='o', linestyle='', color='w', label=m, markerfacecolor=colors[i],
                             markeredgecolor='black', markersize=4.5) for i, m in enumerate(methods)]
    ax.legend(handles=custom_handles, loc='upper center', bbox_to_anchor=(0.5, -0.42), ncol=len(custom_handles),
              frameon=False, handletextpad=0.4, columnspacing=1.0)
    ax.set_title(f'{metric} per Dataset', pad=3)
    ax.set_xlabel('')
    for i in range(df['dataset'].nunique() - 1):
        ax.axvline(i + 0.5, color='black', linestyle='--', linewidth=0.9, zorder=0)
    sns.despine(ax=ax, top=True, right=True)
    ax.grid(False)
    n = df['dataset'].nunique()
    ax.set_xlim(-0.45, n - 0.55)
    ax.margins(x=0)
    plt.tight_layout(pad=0.01)
    plt.subplots_adjust(bottom=0.36)
    for ext in ('svg', 'png', 'pdf'):
        nature_style.finalize(plt.gcf())
        plt.savefig(out_path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.svg/.png/.pdf')


def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ssl, suffix in [(False, '_scvi'), (True, '_scvi_ssl')]:
        df = load(args, ssl)
        df.to_csv(out_dir / f'cell_type_identification_scores{suffix.replace("_scvi", "")}.csv', index=False)
        summary = df.groupby(['dataset', 'method'], sort=False)[['NMI', 'ARI']].mean().round(3)
        print(summary.to_string())
        for metric in ('NMI', 'ARI'):
            plot(df, metric, out_dir / f'benchmarking_comparison_cell_type_{metric.lower()}_{TERRA_MODEL_TIMESTAMP}{suffix}')


if __name__ == '__main__':
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='/nfs/team361/sb75/terra-reproducibility/artifacts/benchmarking/results')
    parser.add_argument('--scvi_dir', default=str(repo / 'artifacts' / 'benchmarking' / 'human_cell_type'))
    parser.add_argument('--sections_dir', default=str(repo / 'artifacts' / 'benchmarking' / 'human_cell_type' / 'sections'))
    parser.add_argument('--output_dir', default=str(repo / 'artifacts' / 'benchmarking' / 'human_cell_type' / 'figures'))
    main(parser.parse_args())
