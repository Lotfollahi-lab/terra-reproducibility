"""
Zero-shot niche identification on the four held-out datasets (Supp. Fig. 9a), scored with the k-grid protocol of
human_niche_benchmark: one Leiden clustering per k = 3, 5, 10, 15, 20 niches on the 15-NN graph of each embedding
(score_k_grid.py). Bars: mean over the five k; dots: the five k.

Scores: <results_dir>/<method>/<dataset>_<method>_k_grid_scores.csv (TERRA 01112025_081731_614, CellPLM,
Nicheformer with the authors' recipe, scGPT-spatial, Novae). Nicheformer has no ISS technology token, so it was not
run on the ISS reproductive tract (human_niche_benchmark/bench_utils.NOT_APPLICABLE); that slot is labelled n/a.
Where Leiden cannot reach a k exactly, the nearest reachable number of niches is used (marked in the note).

Usage (terra environment):
    python plot_niche_identification.py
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
K_GRID = [3, 5, 10, 15, 20]
# benchmark dataset -> figure label, in the order of the original figure
DATASETS = OrderedDict([('xhs1000-39b_1p', 'Xenium\n Eczema'), ('chl59-8b_1p', 'NanoString\n CosMx\n NSCLC'),
                        ('xhs49-1b_1p', 'Xenium\n Melanoma'), ('chr78-11b_1p', 'ISS Cartana\n Reproductive\n Tract')])
# benchmark method key -> figure label
METHOD_KEYS = OrderedDict([('terra', 'TERRA'), ('cellplm', 'CellPLM'), ('nicheformer_rerun', 'Nicheformer'),
                           ('scgpt-spatial', 'scGPT-spatial'), ('novae', 'Novae')])
METHODS = list(METHOD_KEYS.values())
NOT_APPLICABLE = {('nicheformer_rerun', 'chr78-11b_1p')}
NOTE = 'n/a: Nicheformer does not support ISS (no ISS technology token).'


def load(results_dir):
    """k-grid scores of every (method, dataset) pair; raises on missing or incomplete grids."""
    rows, unmatched = [], []
    for m, m_label in METHOD_KEYS.items():
        for d, d_label in DATASETS.items():
            path = Path(results_dir) / m / f'{d}_{m}_k_grid_scores.csv'
            if (m, d) in NOT_APPLICABLE:
                if path.exists():
                    raise ValueError(f'Scores present for a not-applicable pair: {path}')
                continue
            if not path.exists():
                raise FileNotFoundError(path)
            kg = pd.read_csv(path)
            if sorted(kg['k']) != K_GRID:
                raise ValueError(f'Incomplete k-grid in {path}: {sorted(kg["k"])}')
            for r in kg.itertuples():
                if not r.matched:
                    unmatched.append(f'{m_label} {d_label.replace(chr(10), "").replace("  ", " ")}: '
                                     f'k={r.k} -> {r.n_niches} niches')
            rows.append(kg.assign(method=m_label, dataset=d_label)[['method', 'dataset', 'k', 'leiden_resolution',
                                                                   'n_niches', 'matched', 'NMI', 'ARI']])
    return pd.concat(rows, ignore_index=True), unmatched


def plot(df, metric, out_path, note):
    sns.set(style='white')
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    palette = 'Set2'
    kw = dict(x='dataset', y=metric, hue='method', data=df, order=list(DATASETS.values()), hue_order=METHODS, palette=palette,
              dodge=True, ax=ax)
    sns.barplot(errorbar=None, width=0.8, edgecolor='black', linewidth=0.85, **kw)
    sns.stripplot(jitter=False, size=2.5, marker='o', edgecolor='black', linewidth=0.45, alpha=0.75, **kw)

    # n/a label in the empty slot (dodge: width 0.8 split evenly over the methods)
    slot = 0.8 / len(METHODS)
    for method, dataset in NOT_APPLICABLE:
        x = list(DATASETS).index(dataset) - 0.4 + slot * (list(METHOD_KEYS).index(method) + 0.5)
        ax.text(x, 0.01, 'n/a', rotation=90, ha='center', va='bottom', fontsize=6, color='0.35')

    if ax.legend_ is not None:
        ax.legend_.remove()
    colors = sns.color_palette(palette, len(METHODS))
    custom_handles = [Line2D([0], [0], marker='o', linestyle='', color='w', label=m, markerfacecolor=colors[i],
                             markeredgecolor='black', markersize=4.5) for i, m in enumerate(METHODS)]
    ax.legend(handles=custom_handles, loc='upper center', bbox_to_anchor=(0.5, -0.42), ncol=len(custom_handles),
              frameon=False, handletextpad=0.4, columnspacing=1.0)
    ax.set_title(f'{metric} per Dataset', pad=3)
    ax.set_xlabel('')
    for i in range(len(DATASETS) - 1):
        ax.axvline(i + 0.5, color='black', linestyle='--', linewidth=0.9, zorder=0)
    sns.despine(ax=ax, top=True, right=True)
    ax.grid(False)
    ax.set_xlim(-0.45, len(DATASETS) - 0.55)
    ax.margins(x=0)
    plt.tight_layout(pad=0.01)
    plt.subplots_adjust(bottom=0.36)
    ax.text(0.0, -0.62, note, fontsize=6, color='0.35', ha='left', va='top', transform=ax.transAxes)
    for ext in ('svg', 'png', 'pdf'):
        nature_style.finalize(plt.gcf())
        plt.savefig(out_path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out_path}.svg/.png/.pdf')


def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, unmatched = load(args.results_dir)
    note = NOTE + ('\nk not reachable by Leiden (nearest used): ' + '; '.join(unmatched) if unmatched else '')
    df.to_csv(out_dir / 'niche_identification_k_grid_scores.csv', index=False)
    summary = (df.groupby(['dataset', 'method'], sort=False)[['NMI', 'ARI']].mean().round(3)
               .unstack('dataset').reindex(METHODS))
    print(summary.to_string())
    for metric in ('NMI', 'ARI'):
        plot(df, metric, out_dir / f'benchmarking_comparison_k_grid_{metric.lower()}_{TERRA_MODEL_TIMESTAMP}', note)


if __name__ == '__main__':
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default=str(repo / 'artifacts' / 'benchmarking' / 'human'))
    parser.add_argument('--output_dir', default=str(repo / 'artifacts' / 'benchmarking' / 'human_niche_identification'
                                                     / 'figures'))
    main(parser.parse_args())
